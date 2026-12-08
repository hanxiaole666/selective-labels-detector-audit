#!/usr/bin/env python3
"""E1: real selective-label OPE bridge on E2 logged approvals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
BETAS = [0.0, 0.05, 0.10, 0.25, 0.50]
BUDGET = 0.15
B = 500


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def main():
    tr = pd.read_parquet(ROOT.parent / "data" / "raw" / "bureau_e2_train.parquet")
    te = pd.read_parquet(ROOT.parent / "data" / "raw" / "bureau_e2_test.parquet")
    # Use the same processed feature columns as the rest of the paper.
    import sys
    sys.path.insert(0, str(ROOT.parent / "experiments"))
    from run_realdata_validation import build_features
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    acc_tr = tr.approved.to_numpy(bool)
    acc_te = te.approved.to_numpy(bool)
    rule_te = (te.worst_dpd_6m.to_numpy(float) >= 2)

    # Logged propensity and accepted-only outcome models.
    prop = LogisticRegression(max_iter=1000).fit(Xtr, acc_tr)
    e_te = np.clip(prop.predict_proba(Xte)[:, 1], 0.05, 0.95)
    outcome_log = LogisticRegression(max_iter=1000).fit(Xtr[acc_tr], ytr[acc_tr])
    m_log = outcome_log.predict_proba(Xte)[:, 1]
    score_tr = outcome_log.predict_proba(Xtr)[:, 1]

    # Cross-fitted outcome-model selection on accepted training rows.
    acc_idx = np.where(acc_tr)[0]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    aucs = {"logistic": [], "hgb": []}
    for tri, vai in kf.split(acc_idx):
        it, iv = acc_idx[tri], acc_idx[vai]
        ml = LogisticRegression(max_iter=1000).fit(Xtr[it], ytr[it])
        mh = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(Xtr[it], ytr[it])
        aucs["logistic"].append(roc_auc_score(ytr[iv], ml.predict_proba(Xtr[iv])[:, 1]))
        aucs["hgb"].append(roc_auc_score(ytr[iv], mh.predict_proba(Xtr[iv])[:, 1]))
    selected = max(aucs, key=lambda k: np.mean(aucs[k]))
    if selected == "logistic":
        m_selected = LogisticRegression(max_iter=1000).fit(Xtr[acc_tr], ytr[acc_tr]).predict_proba(Xte)[:, 1]
    else:
        m_selected = HistGradientBoostingClassifier(max_iter=100, random_state=42).fit(Xtr[acc_tr], ytr[acc_tr]).predict_proba(Xte)[:, 1]

    score = m_log
    cut = np.quantile(score_tr[acc_tr], 1 - BUDGET)
    rows = []
    rng = np.random.default_rng(42)
    idx = np.arange(len(yte))
    for beta in BETAS:
        pr = score + beta * rule_te.astype(float) * (1 - score)
        dec = pr >= cut
        share = float(dec.mean())
        truth = float(np.sum(dec & (yte == 1)) / len(yte))

        def ips_est(mask):
            take = mask & acc_te
            if not take.any():
                return np.nan
            return float(share * np.sum(yte[take] / e_te[take]) / np.sum(1 / e_te[take]))

        def dr_est(mask, mhat):
            vals = np.where(mask, mhat + acc_te * (yte - mhat) / e_te, 0.0)
            return float(vals.mean())

        estimates = {"snips": ips_est(dec), "dr_logistic": dr_est(dec, m_log),
                     "dr_selected": dr_est(dec, m_selected)}
        boots = {k: [] for k in estimates}
        truths = []
        for _ in range(B):
            s = rng.choice(idx, len(idx), replace=True)
            share_b = float(dec[s].mean())
            truth_b = float(np.sum(dec[s] & (yte[s] == 1)) / len(s))
            truths.append(truth_b)
            for name in estimates:
                if name == "snips":
                    take = dec[s] & acc_te[s]
                    boots[name].append(share_b * np.sum(yte[s][take] / e_te[s][take]) /
                                       np.sum(1 / e_te[s][take]) if take.any() else np.nan)
                else:
                    mhat = m_log if name == "dr_logistic" else m_selected
                    vals = np.where(dec[s], mhat[s] + acc_te[s] * (yte[s] - mhat[s]) / e_te[s][s], 0.0)
                    boots[name].append(float(vals.mean()))
        for name, est in estimates.items():
            arr = np.asarray(boots[name], dtype=float)
            ci = [float(np.nanquantile(arr, .025)), float(np.nanquantile(arr, .975))]
            rows.append({"beta": beta, "estimator": name, "estimate": est,
                         "truth": truth, "bias": est - truth,
                         "ci_lo": ci[0], "ci_hi": ci[1],
                         "cover": bool(ci[0] <= truth <= ci[1]),
                         "rmse": float(np.sqrt(np.nanmean((arr - np.asarray(truths)) ** 2)))})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "e2_ope_bridge.csv", index=False)
    g = df.groupby(["estimator", "beta"]).agg(bias=("bias", "mean"),
        rmse=("rmse", "mean"), cover=("cover", "mean")).reset_index()
    g.to_csv(OUT / "e2_ope_bridge_summary.csv", index=False)

    # Sign recovery of the policy effect relative to beta=0.
    sign_rows = []
    for est, _ in g.groupby("estimator"):
        dall = df[df.estimator == est]
        est0 = float(dall[dall.beta == 0].estimate.iloc[0])
        true0 = float(dall[dall.beta == 0].truth.iloc[0])
        sub = dall[dall.beta > 0]
        est_delta = float(sub.groupby("beta").estimate.mean().mean() - est0)
        true_delta = float(sub.groupby("beta").truth.mean().mean() - true0)
        sign_rows.append({"estimator": est, "estimated_delta": est_delta,
                          "true_delta": true_delta,
                          "sign_match": bool(np.sign(est_delta) == np.sign(true_delta))})
    sign = pd.DataFrame(sign_rows)
    sign.to_csv(OUT / "e2_ope_bridge_sign.csv", index=False)

    payload = {"selected_outcome_model": selected,
               "mean_cv_auc": {k: float(np.mean(v)) for k, v in aucs.items()},
               "sign_summary": sign.to_dict(orient="records")}
    (OUT / "e2_ope_bridge.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
