#!/usr/bin/env python3
"""X1/X2: out-of-sample precision-arbitrage prediction with same-slot sets."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
COVERAGES = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
BUDGETS = [0.05, 0.15, 0.25]
RATIOS = [1, 2, 5, 10, 100]
BETAS = np.round(np.arange(0, 0.2501, 0.01), 4)
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def rule_score(df):
    return 2 * df["worst_dpd_6m"].to_numpy(float) + df["util_avg_6m"].to_numpy(float)


def decision(p, budget):
    return p >= np.quantile(p, 1 - budget)


def slots(p0, pb, budget):
    d0 = decision(p0, budget)
    db = decision(pb, budget)
    return db & ~d0, d0 & ~db


def cost(y, d, ratio):
    return ratio * np.mean(y & ~d) + np.mean((1 - y) & d)


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr, yte = train.y_true.to_numpy(int), test.y_true.to_numpy(int)
    app = train.approved.to_numpy(bool)
    rs_tr, rs_te = rule_score(train), rule_score(test)
    propensity = LogisticRegression(max_iter=1000).fit(Xtr, app)
    e_all = propensity.predict_proba(Xtr)[:, 1]

    rows = []
    for coverage in COVERAGES:
        t_rule = float(np.quantile(rs_tr, 1 - coverage))
        rtr, rte = rs_tr >= t_rule, rs_te >= t_rule
        for seed in range(1, 21):
            perm = np.random.default_rng(seed).permutation(len(train))
            n_cal = max(200, int(len(train) * 0.2))
            cal, fit = perm[:n_cal], perm[n_cal:]
            apt = app[fit]
            model = fit_logistic(Xtr[fit][apt], ytr[fit][apt], CFG)
            sc = np.asarray(predict_logistic(model, Xtr[cal]))
            st = np.asarray(predict_logistic(model, Xte))
            for budget in BUDGETS:
                for ratio in RATIOS:
                    cv = {float(b): [] for b in BETAS}
                    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
                    for tri, vai in kf.split(fit):
                        it, iv = fit[tri], fit[vai]
                        m = fit_logistic(Xtr[it][app[it]], ytr[it][app[it]], CFG)
                        sv = np.asarray(predict_logistic(m, Xtr[iv]))
                        for beta in BETAS:
                            p0 = sv
                            pb = sv + beta * rtr[iv].astype(float) * (1 - sv)
                            d = decision(pb, budget)
                            cv[float(beta)].append(cost(ytr[iv], d, ratio))
                    beta = min(cv, key=lambda b: np.mean(cv[b]))

                    p0c = sc
                    pbc = sc + beta * rtr[cal].astype(float) * (1 - sc)
                    acal, dcal = slots(p0c, pbc, budget)
                    p_add_hat = float(ytr[cal][acal].mean()) if acal.any() else np.nan
                    p_disp_hat = float(ytr[cal][dcal].mean()) if dcal.any() else np.nan

                    # Label-free estimates from calibration-side data only.
                    e_cal = e_all[cal]
                    m_cal = np.asarray(predict_logistic(model, Xtr[cal]))
                    acc_cal = app[cal]
                    y_cal = ytr[cal]

                    def snips_precision(slot):
                        take = slot & acc_cal
                        if not take.any():
                            return np.nan
                        return float(np.sum(y_cal[take] / e_cal[take]) /
                                     np.sum(1.0 / e_cal[take]))

                    def dr_precision(slot):
                        if not slot.any():
                            return np.nan
                        vals = m_cal[slot] + acc_cal[slot] * (y_cal[slot] - m_cal[slot]) / e_cal[slot]
                        return float(vals.mean())

                    p_add_prob = float(sc[acal].mean()) if acal.any() else np.nan
                    p_disp_prob = float(sc[dcal].mean()) if dcal.any() else np.nan
                    p_add_ips, p_disp_ips = snips_precision(acal), snips_precision(dcal)
                    p_add_dr, p_disp_dr = dr_precision(acal), dr_precision(dcal)

                    p0t = st
                    pbt = st + beta * rte.astype(float) * (1 - st)
                    atest, dtest = slots(p0t, pbt, budget)
                    pred = (int(atest.sum()) * p_add_hat - int(dtest.sum()) * p_disp_hat
                            if not np.isnan(p_add_hat) and not np.isnan(p_disp_hat)
                            else np.nan)
                    obs = int(yte[atest].sum() - yte[dtest].sum())
                    rows.append({
                        "coverage": float(rte.mean()), "budget": budget, "ratio": ratio,
                        "seed": seed, "selected_beta": beta,
                        "k_add": int(atest.sum()), "k_disp": int(dtest.sum()),
                        "p_add_hat": p_add_hat, "p_disp_hat": p_disp_hat,
                        "p_add_prob": p_add_prob, "p_disp_prob": p_disp_prob,
                        "p_add_ips": p_add_ips, "p_disp_ips": p_disp_ips,
                        "p_add_dr": p_add_dr, "p_disp_dr": p_disp_dr,
                        "p_add_obs": float(yte[atest].mean()) if atest.any() else np.nan,
                        "p_disp_obs": float(yte[dtest].mean()) if dtest.any() else np.nan,
                        "predicted_delta_tp": pred, "observed_delta_tp": obs,
                        "pred_sign": float(np.sign(pred)) if not np.isnan(pred) else np.nan,
                        "obs_sign": float(np.sign(obs)),
                        "same_slot_sign": (float(np.sign(p_add_hat - p_disp_hat))
                                           if not (np.isnan(p_add_hat) or np.isnan(p_disp_hat)) else np.nan),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "out_of_sample_calibration.csv", index=False)
    g = df.groupby(["coverage", "budget", "ratio"]).agg(
        predicted=("predicted_delta_tp", "mean"), observed=("observed_delta_tp", "mean"),
        p_add_hat=("p_add_hat", "mean"), p_disp_hat=("p_disp_hat", "mean"),
        p_add_obs=("p_add_obs", "mean"), p_disp_obs=("p_disp_obs", "mean"),
        k_add=("k_add", "mean"), k_disp=("k_disp", "mean"),
    ).reset_index()
    g.to_csv(OUT / "out_of_sample_calibration_summary.csv", index=False)

    rng = np.random.default_rng(42)
    metrics = []
    for _ in range(1000):
        s = rng.integers(0, len(g), len(g))
        gd = g.iloc[s]
        slope, intercept = np.polyfit(gd.predicted, gd.observed, 1)
        metrics.append({"r": gd.predicted.corr(gd.observed),
                        "mae": (gd.predicted - gd.observed).abs().mean(),
                        "sign": (np.sign(gd.predicted) == np.sign(gd.observed)).mean(),
                        "slope": slope, "intercept": intercept})
    mt = pd.DataFrame(metrics)
    slope, intercept = np.polyfit(g.predicted, g.observed, 1)
    payload = {
        "n_cells": len(g),
        "pearson_r": float(g.predicted.corr(g.observed)),
        "mae": float((g.predicted - g.observed).abs().mean()),
        "sign_agreement": float((np.sign(g.predicted) == np.sign(g.observed)).mean()),
        "calibration_slope": float(slope), "calibration_intercept": float(intercept),
        "ci95": {c: [float(mt[c].quantile(.025)), float(mt[c].quantile(.975))]
                 for c in ["r", "mae", "sign", "slope", "intercept"]},
        "same_slot_sign_agreement": float((np.sign(g.p_add_hat - g.p_disp_hat) == np.sign(g.observed)).mean()),
    }
    (OUT / "out_of_sample_calibration.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # X1 bridge: compare label, calibrated-score, IPS and DR sign decisions.
    obs_sign = df.groupby(["coverage", "budget", "ratio"]).observed_delta_tp.mean().apply(np.sign)
    versions = {
        "label": ("p_add_hat", "p_disp_hat"),
        "calibrated": ("p_add_prob", "p_disp_prob"),
        "calibrated_ips": ("p_add_ips", "p_disp_ips"),
        "calibrated_dr": ("p_add_dr", "p_disp_dr"),
    }
    bridge_rows = []
    for name, (a, b) in versions.items():
        cell = df.groupby(["coverage", "budget", "ratio"])[[a, b]].mean()
        sign = np.sign(cell[a] - cell[b])
        ok = (sign.reindex(obs_sign.index) == obs_sign).astype(float)
        bridge_rows.append({"version": name, "sign_agreement": float(ok.mean()),
                            "predicted_sign_positive_share": float((sign > 0).mean()),
                            "always_positive_baseline": float((obs_sign > 0).mean()),
                            "lift": float(ok.mean() - (obs_sign > 0).mean())})
    bridge = pd.DataFrame(bridge_rows)
    bridge.to_csv(OUT / "label_free_arbitrage.csv", index=False)
    print(json.dumps(payload, indent=2))
    print(bridge.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
