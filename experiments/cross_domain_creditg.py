#!/usr/bin/env python3
"""Second-domain reproducibility check on OpenML credit-g (German Credit).

Historical approval is simulated from observable fields; default/bad status is
available for all rows and serves as the counterfactual outcome.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "experiments"))
from run_simulation import fit_logistic, predict_logistic  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
BUDGET = 0.15
RATIOS = [1, 2, 5, 10, 100]
BETAS = np.round(np.arange(0.0, 0.2501, 0.01), 4)


def cap_decision(p, thr, budget=BUDGET):
    p = np.asarray(p)
    above = p >= thr
    cap_n = int(np.floor(budget * len(p)))
    if above.sum() <= cap_n:
        return above
    idx = np.where(above)[0]
    chosen = idx[np.argsort(-p[idx], kind="mergesort")[:cap_n]]
    dec = np.zeros(len(p), dtype=bool)
    dec[chosen] = True
    return dec


def main():
    data = fetch_openml(name="credit-g", version=1, as_frame=True)
    X = pd.get_dummies(data.data, drop_first=True).astype(float)
    X = (X - X.mean()) / (X.std() + 1e-8)
    y = (data.target == "bad").astype(int).to_numpy()
    n = len(y)
    rng = np.random.default_rng(42)

    # Historical approval propensity from observable risk proxies.
    risk = (0.8 * X["duration"] + 0.5 * X["credit_amount"]
            - 0.4 * X["savings_status_no_savings"] if "savings_status_no_savings" in X else 0.8 * X["duration"])
    risk = (risk - risk.mean()) / (risk.std() + 1e-8)
    e = np.clip(0.05 + 0.85 / (1 + np.exp(risk)), 0.05, 0.95)
    approved = np.asarray(rng.random(n) < np.asarray(e))

    # Rule: long-duration high-amount cases.
    rule = (X["duration"] > 0.5) & (X["credit_amount"] > 0.2)

    perm = rng.permutation(n)
    tr, te = perm[:700], perm[700:]
    Xtr, Xte = X.iloc[tr].to_numpy(), X.iloc[te].to_numpy()
    ytr, yte = y[tr], y[te]
    attr, rte = approved[tr], approved[te]
    rtr, rfe = rule[tr], rule[te]

    stale = fit_logistic(Xtr[attr], ytr[attr], {"standardize": False, "iterations": 8, "l2": 1e-4})
    score = np.asarray(predict_logistic(stale, Xte))

    rows = []
    for ratio in RATIOS:
        cv = {float(b): [] for b in BETAS}
        for fold in range(3):
            idx = np.array_split(np.arange(len(tr)), 3)[fold]
            m = fit_logistic(Xtr[idx[attr[idx]]], ytr[idx[attr[idx]]],
                             {"standardize": False, "iterations": 8, "l2": 1e-4})
            sc = predict_logistic(m, Xte)
            for beta in BETAS:
                p = sc + beta * rfe.astype(float) * (1 - sc)
                cut = np.quantile(p, 1 - BUDGET)
                dec = cap_decision(p, cut)
                cv[float(beta)].append(ratio * np.mean(yte & ~dec) + np.mean((1 - yte) & dec))
        beta = min(cv, key=lambda b: np.mean(cv[b]))
        p0 = score
        p1 = score + beta * rfe.astype(float) * (1 - score)
        cut0 = np.quantile(p0, 1 - BUDGET)
        d0 = cap_decision(p0, cut0)
        cut1 = np.quantile(p1, 1 - BUDGET)
        d1 = cap_decision(p1, cut1)
        c0 = ratio * np.mean(yte & ~d0) + np.mean((1 - yte) & d0)
        c1 = ratio * np.mean(yte & ~d1) + np.mean((1 - yte) & d1)
        rows.append({"ratio": ratio, "selected_beta": beta,
                     "cost_beta0": c0, "cost_nested": c1, "beta_gain": c0 - c1,
                     "decline": float(d1.mean())})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cross_domain_creditg.csv", index=False)

    p_top = float(yte[score >= np.quantile(score, 1 - BUDGET)].mean())
    p_R = float(yte[rfe].mean())
    band = (score >= np.quantile(score, 0.98 - BUDGET)) & (score < np.quantile(score, 1.02 - BUDGET))
    p_m = float(yte[band].mean())
    blind = (yte == 1) & (~rfe) & (score <= np.quantile(score[~rfe], 0.15))
    omega = float(rfe[yte == 1].mean())
    se = np.sqrt(omega * (1 - omega) / max(1, yte.sum()))
    payload = {
        "dataset": "OpenML credit-g (German Credit), 1000 rows",
        "url": "https://www.openml.org/d/1067",
        "approval": "Bernoulli propensity from duration and credit amount",
        "rule": "duration>0.5 and credit_amount>0.2 (standardised)",
        "n_test": len(yte), "n_pos_test": int(yte.sum()),
        "p_top": p_top, "lambda_star": 1 / p_top - 1,
        "p_R": p_R, "p_m": p_m,
        "omega_all_fraud": omega, "omega_ci95": [omega - 1.96 * se, omega + 1.96 * se],
        "auc": float(roc_auc_score(yte, score)),
        "cost_results": rows,
    }
    (OUT / "cross_domain_creditg.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "cost_results"}, indent=2))
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
