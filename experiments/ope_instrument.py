#!/usr/bin/env python3
"""Fifth audit instrument: IPS/DR policy value when counterfactual labels are masked.

Logged policy is stochastic with known propensity. Outcomes are revealed only
for accepted/logged-positive cases. We estimate the fraud rate among cases that
a target top-B fusion policy would accept, and compare with the oracle that uses
all counterfactual labels.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    BUDGET, RULE_COL, RULE_THRESHOLD, build_features, fit_logistic,
    load_split, predict_logistic,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
BASES = [0.15, 0.35, 0.55]
BETA = 0.10


def main() -> None:
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    yte = test["y_true"].to_numpy(int)
    rule_te = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD

    rows = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        ncal = max(200, int(len(train) * 0.20))
        cal, fit = perm[:ncal], perm[ncal:]
        dfit, dcal = train.iloc[fit], train.iloc[cal]
        Xfit, Xcal = Xtr[fit], Xtr[cal]
        app = dfit["approved"].to_numpy(bool)
        obs = dfit["observable"].to_numpy(bool)
        yfit = dfit["y_true"].to_numpy(int)
        cfg = {"standardize": True, "iterations": 8, "l2": 1e-4}
        stale = fit_logistic(Xfit[app], yfit[app], cfg)
        st = predict_logistic(stale, Xte)
        pt = st + BETA * rule_te.astype(float) * (1 - st)
        cutoff = float(np.quantile(pt, 1 - BUDGET))
        target_accept = pt < cutoff
        oracle = float(yte[target_accept].mean())

        for base in BASES:
            e = np.clip(base + 0.35 * (~rule_te).astype(float), 0.05, 0.95)
            A = rng.random(len(yte)) < e
            Yobs = np.where(A, yte, np.nan)
            # IPS for policy value on target-accepted rows.
            # Self-normalised IPS estimates the mean among target-accepted cases,
            # not the population-weighted mean.
            wnum = np.sum(np.where(target_accept & A, (yte == 1) / e, 0.0))
            wden = np.sum(np.where(target_accept & A, 1.0 / e, 0.0))
            ips = float(wnum / wden) if wden > 0 else np.nan
            # DR with outcome model fitted on logged-accepted observations.
            model = LogisticRegression(solver="liblinear", max_iter=1000)
            model.fit(Xte[A], yte[A])
            m = model.predict_proba(Xte)[:, 1]
            dr_num = np.sum(np.where(target_accept,
                                     m + A * (yte - m) / e, 0.0))
            dr = float(dr_num / target_accept.sum())
            rows.append({"seed": seed, "base": base, "observed_fraction": float(A.mean()),
                         "oracle": oracle, "ips": ips, "dr": dr,
                         "ips_bias": ips - oracle, "dr_bias": dr - oracle})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ope_instrument.csv", index=False)
    g = df.groupby("base").agg(observed=("observed_fraction", "mean"),
                                oracle=("oracle", "mean"),
                                ips_bias=("ips_bias", "mean"),
                                ips_sd=("ips_bias", "std"),
                                dr_bias=("dr_bias", "mean"),
                                dr_sd=("dr_bias", "std")).reset_index()
    g.to_csv(OUT / "ope_instrument_summary.csv", index=False)
    (OUT / "ope_instrument.json").write_text(json.dumps({
        "estimand": "Fraud rate among target-policy accepted cases",
        "logging": "stochastic accept with known propensity; outcomes masked for logged declines",
        "estimators": ["IPS", "DR"],
        "results": g.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
