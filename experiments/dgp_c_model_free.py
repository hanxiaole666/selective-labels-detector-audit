#!/usr/bin/env python3
"""DGP-C: a model-free blind set defined by geometry, not by the evaluated score.

Blind cases are planted in the low-anomaly, rule-unflagged region. The blind
set used for evaluation is y=1 & r=0 & anomaly_score <= benign 85th percentile,
where the anomaly score is a distance to the benign centroid estimated from a
calibration fold. No evaluated model score enters the definition.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_simulation import auc_score, fit_logistic, predict_logistic  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
BETAS = [0.0, 0.05, 0.10, 0.25, 0.50]
RULE_T = 1.3
BUDGET = 0.15
N = 8000


def generate(rng):
    names = ["benign", "m_visible", "r_visible", "blind"]
    probs = [0.92, 0.03, 0.03, 0.02]
    types = rng.choice(4, size=N, p=probs)
    means = {"benign": [0, 0, 0], "m_visible": [2.1, 0, 0],
             "r_visible": [0, 2.4, 0], "blind": [0.45, 0.0, 0.0]}
    sds = {"benign": [1, 1, 1], "m_visible": [0.7, 0.8, 0.8],
           "r_visible": [0.8, 0.5, 0.8], "blind": [0.3, 0.3, 0.3]}
    X = np.empty((N, 3))
    for i, name in enumerate(names):
        m = types == i
        X[m] = rng.normal(means[name], sds[name], size=(int(m.sum()), 3))
    y = np.array([t in (1, 2, 3) for t in types], dtype=int)
    return X, y, np.array(names)[types]


def main():
    rows = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        X, y, types = generate(rng)
        perm = rng.permutation(N)
        ntr, ncal = int(0.5 * N), int(0.2 * N)
        tr, cal, te = perm[:ntr], perm[ntr:ntr+ncal], perm[ntr+ncal:]
        rule_cal = X[cal, 1] > RULE_T
        rule_te = X[te, 1] > RULE_T

        # Accepted channel: rule-unflagged training rows, mirrors Mechanism I.
        acc = ~rule_cal
        cfg = {"standardize": True, "iterations": 8, "l2": 1e-4}
        stale = fit_logistic(X[cal][acc], y[cal][acc], cfg)
        sc = predict_logistic(stale, X[cal])
        st = predict_logistic(stale, X[te])

        # Model-free anomaly score: distance to benign centroid from calibration.
        benign = X[cal][y[cal] == 0]
        mu, sd = benign.mean(axis=0), benign.std(axis=0) + 1e-8
        dist_cal = np.linalg.norm((X[cal] - mu) / sd, axis=1)
        dist_te = np.linalg.norm((X[te] - mu) / sd, axis=1)
        qdist = float(np.quantile(dist_cal[y[cal] == 0], 0.85))
        blind_te = (y[te] == 1) & (~rule_te) & (dist_te <= qdist)

        for beta in BETAS:
            pcal = sc + beta * rule_cal.astype(float) * (1 - sc)
            pte = st + beta * rule_te.astype(float) * (1 - st)
            cut = float(np.quantile(pcal, 1 - BUDGET))
            dec = pte >= cut
            rows.append({"seed": seed, "beta": beta,
                         "n_blind": int(blind_te.sum()),
                         "recall_blind_modelfree": float(dec[blind_te].mean()),
                         "recall_all_blindtype": float(dec[types[te] == "blind"].mean()),
                         "recall_overall": float(dec[y[te] == 1].mean()),
                         "fpr": float(dec[y[te] == 0].mean()),
                         "auc": auc_score(st, y[te])})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dgp_c_model_free.csv", index=False)
    g = df.groupby("beta").agg(n_blind=("n_blind", "mean"),
                               blind=("recall_blind_modelfree", "mean"),
                               blind_sd=("recall_blind_modelfree", "std"),
                               nominal=("recall_all_blindtype", "mean"),
                               overall=("recall_overall", "mean")).reset_index()
    payload = {"definition": "y=1 & rule-unflagged & anomaly distance <= benign 85th percentile",
               "uses_evaluated_model_score": False, "seeds": 20,
               "results": g.to_dict(orient="records")}
    (OUT / "dgp_c_model_free.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
