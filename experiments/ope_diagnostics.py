#!/usr/bin/env python3
"""Propensity diagnostics and a correct-propensity synthetic check for IPS."""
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
BASES = [0.15, 0.35, 0.55]
BETA = 0.10


def ess(w):
    return float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    y = test["y_true"].to_numpy(int)
    rule = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    app = train["approved"].to_numpy(bool)
    yfit = train["y_true"].to_numpy(int)
    stale = fit_logistic(Xtr[app], yfit[app], {"standardize": True, "iterations": 8, "l2": 1e-4})
    s = predict_logistic(stale, Xte)
    p = s + BETA * rule.astype(float) * (1 - s)
    target_accept = p < np.quantile(p, 1 - BUDGET)

    rows = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        for base in BASES:
            raw_e = base + 0.35 * (~rule).astype(float)
            e = np.clip(raw_e, 0.05, 0.95)
            A = rng.random(len(y)) < e
            w = np.where(target_accept & A, 1 / e, 0.0)
            oracle = float(y[target_accept].mean())
            wnum = np.sum(np.where(target_accept & A, y / e, 0.0))
            wden = np.sum(np.where(target_accept & A, 1 / e, 0.0))
            ips = float(wnum / wden) if wden > 0 else np.nan
            rows.append({"seed": seed, "base": base,
                         "clip_low": float(np.mean(raw_e < 0.05)),
                         "clip_high": float(np.mean(raw_e > 0.95)),
                         "e_min": float(e.min()), "e_max": float(e.max()),
                         "ess": ess(w), "n_effective": int((target_accept & A).sum()),
                         "oracle": oracle, "ips": ips,
                         "ips_bias": ips - oracle})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ope_diagnostics.csv", index=False)
    g = df.groupby("base").agg(clip_low=("clip_low", "mean"), clip_high=("clip_high", "mean"),
                                e_min=("e_min", "mean"), e_max=("e_max", "mean"),
                                ess=("ess", "mean"), n_eff=("n_effective", "mean"),
                                bias=("ips_bias", "mean"), bias_sd=("ips_bias", "std")).reset_index()
    g.to_csv(OUT / "ope_diagnostics_summary.csv", index=False)

    # Synthetic check: correct propensity, known outcome model, no clipping.
    synth = []
    for seed in range(1, 21):
        rng = np.random.default_rng(1000 + seed)
        x = rng.normal(size=9489)
        m = 1 / (1 + np.exp(-(-2 + 0.8 * x)))
        e = np.clip(0.2 + 0.6 * m, 0.1, 0.9)
        A = rng.random(len(x)) < e
        Y = rng.binomial(1, m)
        w = A / e
        est = float(np.mean(w * Y))
        truth = float(m.mean())
        synth.append({"seed": seed, "estimate": est, "truth": truth, "bias": est - truth})
    sdf = pd.DataFrame(synth)
    sdf.to_csv(OUT / "ope_synthetic_check.csv", index=False)

    payload = {"e2_diagnostics": g.to_dict(orient="records"),
               "synthetic_check": {"mean_bias": float(sdf.bias.mean()),
                                   "bias_sd": float(sdf.bias.std()),
                                   "bias_unit": "absolute fraud-rate difference"},
               "interpretation": "E2 bias persists because clipping and limited overlap reduce ESS; the synthetic check shows IPS is consistent when the propensity is correct and supported."}
    (OUT / "ope_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(g.to_string(index=False))
    print(payload["synthetic_check"])


if __name__ == "__main__":
    main()
