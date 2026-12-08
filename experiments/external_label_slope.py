#!/usr/bin/env python3
"""X2 external validity: label-availability slope on three domains."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import build_features, fit_logistic, load_split, predict_logistic  # noqa: E402

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def slope_and_rho(score, lab):
    s = (score - score.mean()) / (score.std() + 1e-12)
    m = LogisticRegression(max_iter=1000).fit(s.reshape(-1, 1), lab.astype(int))
    slope = float(m.coef_[0, 0])
    rho = float(spearmanr(s, lab).statistic)
    return slope, rho, float(lab.mean())


def e2_domain(flag="approved"):
    """Natural label-acquisition flags in E2: lender approval and bureau visibility."""
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app, ytr = tr.approved.to_numpy(bool), tr.y_true.to_numpy(int)
    m = fit_logistic(Xtr[app], ytr[app], CFG)
    score = np.asarray(predict_logistic(m, Xte))
    lab = te.approved.to_numpy(bool) if flag == "approved" else te.observable.to_numpy(bool)
    return score, lab


def uci_domain():
    df = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    y = df["default payment next month"].to_numpy(int)
    X = df.drop(columns=["ID", "default payment next month"]).astype(float)
    X = (X - X.mean()) / (X.std() + 1e-8)
    risk = 0.8 * (df["PAY_0"].to_numpy(float) > 0) - 0.3 * X["LIMIT_BAL"].to_numpy()
    risk = (risk - risk.mean()) / (risk.std() + 1e-8)
    e = np.clip(0.05 + 0.85 / (1 + np.exp(risk)), 0.05, 0.95)
    rng = np.random.default_rng(42)
    approved = rng.random(len(y)) < e
    perm = rng.permutation(len(y)); tr, te = perm[:24000], perm[24000:]
    m = LogisticRegression(max_iter=1000).fit(X.iloc[tr][approved[tr]], y[tr][approved[tr]])
    score = m.predict_proba(X.iloc[te])[:, 1]
    return score, approved[te]


def creditg_domain():
    from sklearn.datasets import fetch_openml
    data = fetch_openml(name="credit-g", version=1, as_frame=True)
    X = pd.get_dummies(data.data, drop_first=True).astype(float)
    X = (X - X.mean()) / (X.std() + 1e-8)
    y = (data.target == "bad").astype(int).to_numpy()
    rng = np.random.default_rng(42)
    risk = (0.8 * X["duration"] + 0.5 * X["credit_amount"]
            - 0.4 * X["savings_status_no_savings"] if "savings_status_no_savings" in X else 0.8 * X["duration"])
    risk = (risk - risk.mean()) / (risk.std() + 1e-8)
    e = np.clip(0.05 + 0.85 / (1 + np.exp(risk)), 0.05, 0.95)
    approved = rng.random(len(y)) < e
    Xtr, Xte, ytr, _, atr, _ = train_test_split(X, y, approved, test_size=.4, random_state=42, stratify=y)
    m = LogisticRegression(max_iter=1000).fit(Xtr[atr], ytr[atr])
    score = m.predict_proba(Xte)[:, 1]
    return score, approved[Xte.index]


def main():
    rows = []
    specs = [("E2 approved", lambda: e2_domain("approved"), "natural"),
             ("E2 observable", lambda: e2_domain("observable"), "natural"),
             ("UCI", uci_domain, "simulated"),
             ("credit-g", creditg_domain, "simulated")]
    for name, fn, flag_type in specs:
        score, lab = fn()
        slope, rho, rate = slope_and_rho(score, lab)
        predicted = "location risk" if slope < -0.2 else "location plausible"
        rows.append({"domain": name, "flag_type": flag_type, "n": len(score), "label_rate": rate,
                     "logit_slope_per_sd": slope, "spearman": rho,
                     "predicted_regime": predicted})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "external_label_slope.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
