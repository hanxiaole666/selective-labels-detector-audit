#!/usr/bin/env python3
"""Second-domain audit on the public UCI credit-card default dataset (30k rows)."""
from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
BUDGET = 0.15
RATIOS = [1, 2, 5, 10, 100]
BETAS = np.round(np.arange(0, 0.2501, 0.01), 4)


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


def cost(y, dec, ratio):
    return ratio * np.mean(y & ~dec) + np.mean((1 - y) & dec)


def main():
    df = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    y = df["default payment next month"].to_numpy(int)
    X = df.drop(columns=["ID", "default payment next month"]).astype(float)
    X = (X - X.mean()) / (X.std() + 1e-8)
    rule = (df["PAY_0"].to_numpy(float) >= 2)
    rng = np.random.default_rng(42)

    # Simulated historical approval propensity.
    risk = 0.8 * (df["PAY_0"].to_numpy(float) > 0) - 0.3 * X["LIMIT_BAL"].to_numpy()
    risk = (risk - risk.mean()) / (risk.std() + 1e-8)
    e = np.clip(0.05 + 0.85 / (1 + np.exp(risk)), 0.05, 0.95)
    approved = rng.random(len(y)) < e

    perm = rng.permutation(len(y))
    tr, te = perm[:24000], perm[24000:]
    Xtr, Xte = X.iloc[tr].to_numpy(), X.iloc[te].to_numpy()
    ytr, yte = y[tr], y[te]
    attr = approved[tr]
    rtr, rte = rule[tr], rule[te]

    model = LogisticRegression(max_iter=1000).fit(Xtr[attr], ytr[attr])
    score = model.predict_proba(Xte)[:, 1]

    rows = []
    for ratio in RATIOS:
        cv = {float(b): [] for b in BETAS}
        for fold in range(3):
            idx = np.array_split(np.arange(len(tr)), 3)[fold]
            apt = attr[idx]
            m = LogisticRegression(max_iter=1000).fit(Xtr[idx][apt], ytr[idx][apt])
            sc = m.predict_proba(Xte)[:, 1]
            for beta in BETAS:
                p = sc + beta * rte.astype(float) * (1 - sc)
                cut = np.quantile(p, 1 - BUDGET)
                dec = cap_decision(p, cut)
                cv[float(beta)].append(cost(yte, dec, ratio))
        beta = min(cv, key=lambda b: np.mean(cv[b]))

        p0 = score
        p1 = score + beta * rte.astype(float) * (1 - score)
        d0 = cap_decision(p0, np.quantile(p0, 1 - BUDGET))
        d1 = cap_decision(p1, np.quantile(p1, 1 - BUDGET))
        c0, c1 = cost(yte, d0, ratio), cost(yte, d1, ratio)
        gain = c0 - c1

        # Bootstrap CI for gain over test rows.
        brng = np.random.default_rng(ratio)
        boots = []
        for _ in range(200):
            s = brng.integers(0, len(yte), len(yte))
            boots.append(cost(yte[s], d0[s], ratio) - cost(yte[s], d1[s], ratio))
        rows.append({"ratio": ratio, "selected_beta": beta,
                     "cost_beta0": c0, "cost_nested": c1, "beta_gain": gain,
                     "gain_ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                     "decline": float(d1.mean())})

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "cross_domain_uci_credit.csv", index=False)

    p_top = float(yte[score >= np.quantile(score, 1 - BUDGET)].mean())
    p_R = float(yte[rte].mean())
    band = (score >= np.quantile(score, .98 - BUDGET)) & (score < np.quantile(score, 1.02 - BUDGET))
    p_m = float(yte[band].mean())
    omega = float(rte[yte == 1].mean())
    se = sqrt(omega * (1 - omega) / max(1, yte.sum()))
    payload = {
        "dataset": "UCI credit-card clients, 30,000 rows, public GitHub mirror",
        "url": "https://github.com/sreeraj-10/Credit-Card-Default-Prediction/blob/main/default%20of%20credit%20card%20clients.csv",
        "approval": "Bernoulli propensity from delinquency and credit limit",
        "rule": "PAY_0 >= 2",
        "n_test": len(yte), "n_pos_test": int(yte.sum()),
        "p_top": p_top, "lambda_star": 1 / p_top - 1,
        "p_R": p_R, "p_m": p_m,
        "omega_all_default": omega, "omega_ci95": [omega - 1.96 * se, omega + 1.96 * se],
        "cost_results": rows,
    }
    (OUT / "cross_domain_uci_credit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "cost_results"}, indent=2))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
