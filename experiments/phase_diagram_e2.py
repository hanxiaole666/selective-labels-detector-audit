#!/usr/bin/env python3
"""E2 real-data phase diagram over rule coverage, budget and cost ratio.

Rule score is an auditable composite of observed delinquency and utilisation:
    RS = 2*worst_dpd_6m + util_avg_6m.
The frozen E2 rule RS>=2 corresponds to the primary paper setting.
Beta is selected by inner CV on training data and evaluated once on test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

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
BETAS = np.round(np.arange(0.0, 0.2501, 0.01), 4)
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def rule_score(df):
    return 2 * df["worst_dpd_6m"].to_numpy(float) + df["util_avg_6m"].to_numpy(float)


def cap_decision(priority, threshold, budget):
    above = priority >= threshold
    cap_n = int(np.floor(budget * len(priority)))
    if above.sum() <= cap_n:
        return above
    idx = np.where(above)[0]
    chosen = idx[np.argsort(-priority[idx], kind="mergesort")[:cap_n]]
    dec = np.zeros(len(priority), dtype=bool)
    dec[chosen] = True
    return dec


def choose_threshold(pcal, ycal, ratio, budget):
    best_u, best_thr = -np.inf, np.inf
    for thr in np.quantile(pcal, np.linspace(0.50, 0.999, 100)):
        dec = cap_decision(pcal, thr, budget)
        if dec.mean() > budget + 1e-12:
            continue
        u = -(ratio * np.sum(ycal & ~dec) + np.sum((1 - ycal) & dec))
        if u > best_u:
            best_u, best_thr = u, thr
    return float(best_thr)


def cost(y, dec, ratio):
    return ratio * np.mean(y & ~dec) + np.mean((1 - y) & dec)


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr, yte = train.y_true.to_numpy(int), test.y_true.to_numpy(int)
    app = train.approved.to_numpy(bool)
    rs_tr, rs_te = rule_score(train), rule_score(test)
    nte = len(yte)

    rows = []
    for coverage in COVERAGES:
        # Threshold defined on training only; realised test coverage recorded.
        t_rule = float(np.quantile(rs_tr, 1 - coverage))
        rtr, rfe = rs_tr >= t_rule, rs_te >= t_rule
        realised = float(rfe.mean())
        p_R = float(yte[rfe].mean()) if rfe.any() else np.nan

        # Score model (stale accepted-only) once per seed; inner CV for beta selection.
        for seed in range(1, 21):
            perm = np.random.default_rng(seed).permutation(len(train))
            stale = fit_logistic(Xtr[perm[app[perm]]], ytr[perm[app[perm]]], CFG)
            ste = predict_logistic(stale, Xte)
            for budget in BUDGETS:
                cut0 = float(np.quantile(ste, 1 - budget))
                band = (ste >= np.quantile(ste, 0.98 - budget)) & (ste < np.quantile(ste, 1.02 - budget))
                p_m = float(yte[band].mean()) if band.any() else np.nan
                for ratio in RATIOS:
                    cv = {float(b): [] for b in BETAS}
                    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
                    for tri, vai in kf.split(np.arange(len(train))):
                        it, iv = perm[tri], perm[vai]
                        apt = app[it]
                        if apt.sum() < 50:
                            continue
                        m = fit_logistic(Xtr[it][apt], ytr[it][apt], CFG)
                        pv = predict_logistic(m, Xte)  # evaluate on test only after selection? replaced below
                        # Use held-out training rows for CV evaluation.
                        sc_val = predict_logistic(m, Xtr[iv])
                        for beta in BETAS:
                            pval = sc_val + beta * rtr[iv].astype(float) * (1 - sc_val)
                            cut = float(np.quantile(pval, 1 - budget))
                            dec = cap_decision(pval, cut, budget)
                            cv[float(beta)].append(cost(ytr[iv], dec, ratio))
                    beta = min(cv, key=lambda b: np.mean(cv[b])) if cv else 0.0

                    p0 = ste
                    p1 = ste + beta * rfe.astype(float) * (1 - ste)
                    cut0c = float(np.quantile(p0, 1 - budget))
                    dec0 = cap_decision(p0, cut0c, budget)
                    # Outer threshold selected on a deterministic training calibration block.
                    cal = perm[: max(200, int(len(train) * 0.2))]
                    sc_cal = predict_logistic(stale, Xtr[cal])
                    pcal = sc_cal + beta * rtr[cal].astype(float) * (1 - sc_cal)
                    thr = choose_threshold(pcal, ytr[cal], ratio, budget)
                    dec1 = cap_decision(p1, thr, budget)
                    added = dec1 & ~dec0
                    displaced = dec0 & ~dec1
                    k_added, k_displaced = int(added.sum()), int(displaced.sum())
                    obs_delta_tp = int(yte[dec1].sum() - yte[dec0].sum())
                    pred_delta_tp = k_added * p_R - k_displaced * p_m
                    rows.append({
                        "coverage_target": coverage, "coverage_realised": realised,
                        "budget": budget, "ratio": ratio, "seed": seed,
                        "selected_beta": beta, "p_R": p_R, "p_m": p_m,
                        "lambda_star": 1 / p_R - 1 if p_R and p_R > 0 else np.nan,
                        "k_added": k_added, "k_displaced": k_displaced,
                        "predicted_delta_tp": pred_delta_tp,
                        "observed_delta_tp": obs_delta_tp,
                        "cost_beta0": cost(yte, dec0, ratio),
                        "cost_nested": cost(yte, dec1, ratio),
                        "beta_gain": cost(yte, dec0, ratio) - cost(yte, dec1, ratio),
                        "decline": float(dec1.mean()),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase_diagram_e2.csv", index=False)
    g = df.groupby(["coverage_realised", "budget", "ratio"]).agg(
        selected_beta=("selected_beta", "mean"),
        p_R=("p_R", "mean"), p_m=("p_m", "mean"),
        beta_gain=("beta_gain", "mean"), positive=("beta_gain", lambda x: float((x > 0).mean())),
    ).reset_index().round(6)
    g.to_csv(OUT / "phase_diagram_e2_summary.csv", index=False)
    payload = {
        "rule_score": "RS = 2*worst_dpd_6m + util_avg_6m",
        "prediction": "beta gain positive when p_R > p_m and lambda >= lambda_star",
        "falsifiable_check": "at 3-5% coverage p_R was expected 0.45-0.55",
        "max_p_R": float(g.p_R.max()),
        "positive_beta_gain_fraction": float((g.beta_gain > 0).mean()),
    }
    (OUT / "phase_diagram_e2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(g[g.ratio == 5].to_string(index=False))


if __name__ == "__main__":
    main()
