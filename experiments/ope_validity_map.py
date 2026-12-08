#!/usr/bin/env python3
"""OPE validity map: propensity misspecification and clipping arms."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ARMS = ["correct", "mild", "severe"]
CLIPS = [0.01, 0.05, 0.10]
N = 9489
SEEDS = 20


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def design(x, arm):
    if arm == "correct":
        return np.column_stack([x[:, 0], x[:, 1], x[:, 2], x[:, 0] ** 2])
    if arm == "mild":
        return np.column_stack([x[:, 0], x[:, 1]])
    return x[:, [0]]


def main():
    rows = []
    for seed in range(1, SEEDS + 1):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(N, 3))
        m = sigmoid(-2.0 + 0.8 * x[:, 0] + 0.5 * x[:, 1] + 0.3 * x[:, 2] + 0.4 * x[:, 0] ** 2)
        e_true = np.clip(0.15 + 0.7 * m, 0.08, 0.92)
        A = rng.random(N) < e_true
        Y = rng.binomial(1, m)
        # Target policy is shifted from logging: accept lower-utilisation tail.
        target = x[:, 0] + 0.5 * x[:, 1] < np.quantile(x[:, 0] + 0.5 * x[:, 1], 0.75)
        truth = float(Y[target].mean())

        for arm in ARMS:
            fitted_e = LogisticRegression(max_iter=1000, solver="lbfgs").fit(design(x, arm), A).predict_proba(design(x, arm))[:, 1]
            for gamma in CLIPS:
                e = np.clip(fitted_e, gamma, 1 - gamma)
                w = np.where(target & A, 1 / e, 0.0)
                wsum = w.sum()
                ips = float(np.sum(np.where(target & A, Y / e, 0.0)) / wsum) if wsum > 0 else np.nan
                ess = float(wsum ** 2 / np.sum(w ** 2)) if wsum > 0 else 0.0
                # DR with outcome model fit on logged accepted observations.
                om = LogisticRegression(max_iter=1000, solver="lbfgs").fit(design(x[A], "correct"), Y[A])
                mhat = om.predict_proba(design(x, "correct"))[:, 1]
                dr = float(np.sum(np.where(target, mhat + A * (Y - mhat) / e, 0.0)) / target.sum())
                # Normal-approx SE for SNIPS.
                var = np.sum(np.where(target & A, (Y / e - ips) ** 2, 0.0)) / (wsum ** 2)
                se = float(np.sqrt(var)) if var > 0 else np.nan
                lo, hi = ips - 1.96 * se, ips + 1.96 * se
                rows.append({"seed": seed, "arm": arm, "clip": gamma,
                             "truth": truth, "ips": ips, "dr": dr,
                             "ips_bias": ips - truth, "dr_bias": dr - truth,
                             "ess": ess, "cover": bool(lo <= truth <= hi)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ope_validity_map.csv", index=False)
    g = df.groupby(["arm", "clip"]).agg(
        ips_bias=("ips_bias", "mean"), ips_sd=("ips_bias", "std"),
        dr_bias=("dr_bias", "mean"), dr_sd=("dr_bias", "std"),
        ess=("ess", "mean"), coverage=("cover", "mean")).reset_index()
    g.to_csv(OUT / "ope_validity_map_summary.csv", index=False)
    (OUT / "ope_validity_map.json").write_text(json.dumps({
        "arms": ARMS, "clipping": CLIPS, "n": N, "seeds": SEEDS,
        "result": g.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
