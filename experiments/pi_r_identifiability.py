#!/usr/bin/env python3
"""Corrected X3/B1: label-observation rate among rule hits as the identification parameter."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
TARGETS = [0.1, 0.3, 0.5, 0.7, 0.9]
BETA = 0.05
BUDGET = 0.15


def pi_r_weights(rule, approved, current, target):
    w = np.ones(len(rule), dtype=float)
    hit_lab = rule & approved
    hit_unlab = rule & ~approved
    if current > 0:
        w[hit_lab] = target / current
    if current < 1:
        w[hit_unlab] = (1 - target) / (1 - current)
    return w


def ess(w):
    return float(w.sum() ** 2 / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0


def e2_curve():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app_tr = tr.approved.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    rule = te.worst_dpd_6m.to_numpy(float) >= 2
    app_te = te.approved.to_numpy(bool)
    model = fit_logistic(Xtr[app_tr], ytr[app_tr], {"standardize": True, "iterations": 8, "l2": 1e-4})
    score = np.asarray(predict_logistic(model, Xte))
    # Calibration-derived cutoff on the test score distribution for a fixed audit cell.
    cut_s = float(np.quantile(score, 1 - BUDGET))
    d0 = score >= cut_s
    pr = score + BETA * rule.astype(float) * (1 - score)
    cut_p = float(np.quantile(pr, 1 - BUDGET))
    db = pr >= cut_p
    added, disp = db & ~d0, d0 & ~db
    current = float(app_te[rule].mean()) if rule.any() else 0.0
    prop = LogisticRegression(max_iter=1000).fit(Xtr, app_tr)
    e = np.clip(prop.predict_proba(Xte)[:, 1], 0.05, 0.95)

    rows = []
    for target in TARGETS:
        w = pi_r_weights(rule, app_te, current, target)
        achieved = float(np.average(app_te[rule], weights=w[rule])) if rule.any() else np.nan
        w_add = w[added] / e[added]
        w_disp = w[disp] / e[disp]
        pa = (float(np.average(yte[added & app_te], weights=w[added & app_te] / e[added & app_te]))
              if (added & app_te).any() else np.nan)
        pd_ = (float(np.average(yte[disp & app_te], weights=w[disp & app_te] / e[disp & app_te]))
               if (disp & app_te).any() else np.nan)
        true_gap = float(yte[added].mean() - yte[disp].mean()) if added.any() and disp.any() else np.nan
        est_gap = pa - pd_
        rows.append({"domain": "E2", "target_piR": target, "achieved_piR": achieved,
                     "ESS": ess(w[rule]), "true_gap": true_gap, "estimated_gap": est_gap,
                     "sign_match": bool(np.sign(true_gap) == np.sign(est_gap))})
    return pd.DataFrame(rows)


def dgpc_curve():
    rows = []
    for target in TARGETS:
        matches, achieved = [], []
        for seed in range(20):
            r = np.random.default_rng(seed + 42)
            n = 4000
            X = r.normal(size=(n, 5))
            b = np.array([1.2, -0.8, 0.6, 0.0, 0.4])
            p = 1 / (1 + np.exp(-X @ b))
            y = r.binomial(1, p)
            rule = r.binomial(1, 0.2, n).astype(bool)
            # Rule hits carry higher risk, with systematic label missingness controlled by pi_R.
            y[rule] = r.binomial(1, np.clip(p[rule] + 0.15, 0, 1))
            pi = np.full(n, 0.5)
            pi[rule] = target
            app = r.binomial(1, pi).astype(bool)
            if rule.sum() < 20 or app.sum() < 100:
                continue
            achieved.append(float(app[rule].mean()))
            m = LogisticRegression(max_iter=500).fit(X[app], y[app])
            score = m.predict_proba(X)[:, 1]
            cut_s = np.quantile(score, 1 - BUDGET)
            d0 = score >= cut_s
            pr = score + BETA * rule * (1 - score)
            cut_p = np.quantile(pr, 1 - BUDGET)
            db = pr >= cut_p
            added, disp = db & ~d0, d0 & ~db
            if not added.any() or not disp.any() or not (added & app).any() or not (disp & app).any():
                continue
            pa = np.average(y[added & app], weights=1 / pi[added & app])
            pd_ = np.average(y[disp & app], weights=1 / pi[disp & app])
            true_gap = y[added].mean() - y[disp].mean()
            matches.append(float(np.sign(true_gap) == np.sign(pa - pd_)))
        rows.append({"domain": "DGP-C", "target_piR": target,
                     "achieved_piR": float(np.mean(achieved)) if achieved else np.nan,
                     "ESS": len(matches), "true_gap": np.nan, "estimated_gap": np.nan,
                     "sign_match": float(np.mean(matches)) if matches else np.nan})
    return pd.DataFrame(rows)


def main():
    e2 = e2_curve(); sim = dgpc_curve()
    df = pd.concat([e2, sim], ignore_index=True)
    df.to_csv(OUT / "pi_r_identifiability.csv", index=False)
    payload = {
        "parameter": "bar_pi_R = P(label observed | rule hit)",
        "e2_current_piR": float(load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet").approved.to_numpy(bool)[load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet").worst_dpd_6m.to_numpy(float) >= 2].mean()),
        "rows": df.to_dict(orient="records"),
    }
    (OUT / "pi_r_identifiability.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for domain, d in df.groupby("domain"):
        ax.plot(d.target_piR, d.sign_match, "o-", label=domain)
    ax.axhline(0.5, color="grey", ls="--", label="random sign")
    ax.set_xlabel("label-observation rate among rule hits")
    ax.set_ylabel("sign recovery")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig20_pi_r_map.png", dpi=200)
    plt.close(fig)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
