#!/usr/bin/env python3
"""X1/X2: label source by availability-rate grid on UCI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEED = 42


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return c-h, c+h


def main():
    df = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = df[ycol].to_numpy(int)
    X = df.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    score = m.predict_proba(Xte)[:, 1]
    n = len(yte)
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15*n)]] = True
    band = np.zeros(n, bool); band[order[int(.29*n):int(.31*n)]] = True

    rows = []
    for source in ["outcome", "approval"]:
        for rate in [0.94, 0.70, 0.50, 0.40]:
            rng = np.random.default_rng(SEED)
            if source == "outcome":
                lab = rng.random(n) < rate
            else:
                # decreasing availability with score, rescaled to the target mean rate
                base = np.exp(-2.5 * score)
                p = rate * base / base.mean()
                p = np.clip(p, 0, 1)
                lab = rng.random(n) < p
            ptop = float(yte[top & lab].mean()); pb = float(yte[band & lab].mean())
            ls, lf = 1/ptop - 1, 1/pb - 1
            rows.append({"source": source, "target_rate": rate, "achieved_rate": float(lab.mean()),
                         "n_top": int((top & lab).sum()), "n_B": int((band & lab).sum()),
                         "p_top": ptop, "p_B": pb, "contrast": ptop-pb,
                         "lambda_star": ls, "lambda_feas": lf, "width": lf-ls})
    full_ptop = float(yte[top].mean()); full_pb = float(yte[band].mean())
    full_width = (1/full_pb - 1) - (1/full_ptop - 1)
    df2 = pd.DataFrame(rows)
    df2["width_rel_error"] = (df2.width - full_width)/full_width
    df2.to_csv(OUT / "source_rate_grid.csv", index=False)
    # Budget calculator: analytic n_eff for a target contrast.
    calc = []
    for d in [0.1172, 0.05, 0.02, 0.0086]:
        for p in [0.15, 0.25]:
            calc.append({"d": d, "p": p, "z": 1.96,
                         "n_eff_required": 4*1.96**2*p*(1-p)/d**2})
    pd.DataFrame(calc).to_csv(OUT / "audit_budget_calculator.csv", index=False)
    print(json.dumps({"full_width": full_width, "rows": df2.round(4).to_dict(orient="records")}, indent=2))


if __name__ == "__main__":
    main()
