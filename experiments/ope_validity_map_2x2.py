#!/usr/bin/env python3
"""X4: OPE validity map with propensity x outcome misspecification."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
ARMS = ["correct", "mild", "severe"]
CLIPS = [0.01, 0.05, 0.10]
N, SEEDS = 9489, 20


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def pdesign(x, arm):
    if arm == "correct":
        return np.column_stack([x[:, 0], x[:, 1], x[:, 2], x[:, 0] ** 2])
    if arm == "mild":
        return np.column_stack([x[:, 0], x[:, 1]])
    return x[:, [0]]


def odesign(x, arm):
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
        m = sigmoid(-2 + 0.8 * x[:, 0] + 0.5 * x[:, 1] + 0.3 * x[:, 2] + 0.4 * x[:, 0] ** 2)
        e_true = np.clip(0.15 + 0.7 * m, 0.08, 0.92)
        A = rng.random(N) < e_true
        Y = rng.binomial(1, m)
        target = x[:, 0] + 0.5 * x[:, 1] < np.quantile(x[:, 0] + 0.5 * x[:, 1], 0.75)
        truth = float(Y[target].mean())

        for parm in ARMS:
            phat = LogisticRegression(max_iter=1000).fit(pdesign(x, parm), A).predict_proba(pdesign(x, parm))[:, 1]
            for gamma in CLIPS:
                e = np.clip(phat, gamma, 1 - gamma)
                clip_fraction = float(np.mean(target & A & ((phat < gamma) | (phat > 1 - gamma))))
                w = np.where(target & A, 1 / e, 0.0)
                wsum = w.sum()
                ips = float(np.sum(np.where(target & A, Y / e, 0.0)) / wsum)
                ess = float(wsum ** 2 / np.sum(w ** 2))
                ips_var = np.sum(np.where(target & A, (Y / e - ips) ** 2, 0.0)) / wsum ** 2
                ips_se = float(np.sqrt(ips_var))
                ips_cover = bool(ips - 1.96 * ips_se <= truth <= ips + 1.96 * ips_se)

                for oarm in ARMS:
                    om = LogisticRegression(max_iter=1000).fit(odesign(x[A], oarm), Y[A])
                    mhat = om.predict_proba(odesign(x, oarm))[:, 1]
                    dr_terms = np.where(target, mhat + A * (Y - mhat) / e, 0.0)
                    dr = float(dr_terms.sum() / target.sum())
                    phi = np.where(target, (mhat - dr) + A * (Y - mhat) / e, 0.0) / target.sum()
                    dr_se = float(np.sqrt(np.sum(phi ** 2)))
                    dr_cover = bool(dr - 1.96 * dr_se <= truth <= dr + 1.96 * dr_se)
                    rows.append({"seed": seed, "prop_arm": parm, "outcome_arm": oarm,
                                 "clip": gamma, "truth": truth, "ips": ips, "dr": dr,
                                 "ips_bias": ips - truth, "dr_bias": dr - truth,
                                 "ips_se": ips_se, "dr_se": dr_se,
                                 "ips_width": 2 * 1.96 * ips_se,
                                 "dr_width": 2 * 1.96 * dr_se,
                                 "ips_cover": ips_cover, "dr_cover": dr_cover,
                                 "ess": ess, "clip_fraction": clip_fraction})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ope_validity_map_2x2.csv", index=False)
    g = df.groupby(["prop_arm", "outcome_arm", "clip"]).agg(
        ips_bias=("ips_bias", "mean"), ips_sd=("ips_bias", "std"),
        ips_cover=("ips_cover", "mean"), dr_bias=("dr_bias", "mean"),
        dr_sd=("dr_bias", "std"), dr_cover=("dr_cover", "mean"),
        ess=("ess", "mean"), ips_width=("ips_width", "mean"),
        dr_width=("dr_width", "mean"), clip_fraction=("clip_fraction", "mean")).reset_index()
    g.to_csv(OUT / "ope_validity_map_2x2_summary.csv", index=False)
    (OUT / "ope_validity_map_2x2.json").write_text(json.dumps({
        "design": "3 propensity arms x 3 outcome arms x 3 clipping levels",
        "ci_construction": "per-seed normal approximation using influence-function SE; coverage is across 20 seeds, widths are averaged across seeds",
        "columns": ["ips_bias", "ips_sd", "ips_cover", "dr_bias", "dr_sd", "dr_cover", "ess", "ips_width", "dr_width", "clip_fraction"],
        "result": g.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
