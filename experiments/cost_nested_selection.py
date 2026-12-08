#!/usr/bin/env python3
"""Nested beta selection: inner CV chooses beta; outer test evaluates once.

This removes the test-set model-selection bias in the previous cost sweep.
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
    BUDGET, RULE_COL, RULE_THRESHOLD, build_features, fit_logistic,
    load_split, predict_logistic,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
RATIOS = [1, 2, 5, 10, 20, 50, 100]
BETAS = np.round(np.arange(0.0, 0.2501, 0.01), 4)
CFG_LR = {"standardize": True, "iterations": 8, "l2": 1e-4}


def cap_decision(priority, threshold, budget=BUDGET):
    above = priority >= threshold
    cap_n = int(np.floor(budget * len(priority)))
    if above.sum() <= cap_n:
        return above
    idx = np.where(above)[0]
    chosen = idx[np.argsort(-priority[idx], kind="mergesort")[:cap_n]]
    dec = np.zeros(len(priority), dtype=bool)
    dec[chosen] = True
    return dec


def fit_scores(Xtr, ytr, apptr, obs, seed):
    """Fit stale/refreshed logistic on a training block; return calibration/test scores."""
    rng = np.random.default_rng(seed)
    stale = fit_logistic(Xtr[apptr], ytr[apptr], CFG_LR)
    cand = np.where((~apptr) & obs)[0]
    idx = cand[rng.random(len(cand)) < 0.20] if len(cand) else cand
    ref = fit_logistic(np.vstack([Xtr[apptr], Xtr[idx]]),
                       np.concatenate([ytr[apptr], ytr[idx]]), CFG_LR)
    return stale, ref


def choose_threshold(priority_cal, y_cal, ratio):
    best_u, best_thr = -np.inf, np.inf
    for thr in np.quantile(priority_cal, np.linspace(0.50, 0.999, 180)):
        dec = cap_decision(priority_cal, thr)
        fn = np.sum(y_cal & ~dec)
        fp = np.sum((1 - y_cal) & dec)
        u = -(ratio * fn + fp)
        if u > best_u:
            best_u, best_thr = u, thr
    return float(best_thr)


def cost_of(y, dec, ratio):
    fn = np.mean(y & ~dec)
    fp = np.mean((1 - y) & dec)
    return ratio * fn + fp, fn, fp


def main() -> None:
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr_all = train["y_true"].to_numpy(int)
    yte = test["y_true"].to_numpy(int)
    ruletr_all = train[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    rulete = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    obs_all = train["observable"].to_numpy(bool)
    app_all = train["approved"].to_numpy(bool)
    nte = len(yte)

    rows = []
    cv_rows = []
    for seed in range(1, 51):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_cal = max(200, int(len(train) * 0.20))
        outer_cal, fit_idx = perm[:n_cal], perm[n_cal:]
        Xfit, Xcal = Xtr[fit_idx], Xtr[outer_cal]
        yfit, ycal = ytr_all[fit_idx], ytr_all[outer_cal]
        rule_fit, rule_cal = ruletr_all[fit_idx], ruletr_all[outer_cal]
        app_fit, obs_fit = app_all[fit_idx], obs_all[fit_idx]

        stale_outer, ref_outer = fit_scores(Xfit, yfit, app_fit, obs_fit, seed)
        st = predict_logistic(ref_outer, Xte)
        sc = predict_logistic(ref_outer, Xcal)

        # Inner CV beta selection using only training rows.
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        cv_cost = {r: {float(b): [] for b in BETAS} for r in RATIOS}
        for inner_fit, inner_val in kf.split(fit_idx):
            idx_fit, idx_val = fit_idx[inner_fit], fit_idx[inner_val]
            Xi, Xv = Xtr[idx_fit], Xtr[idx_val]
            yi, yv = ytr_all[idx_fit], ytr_all[idx_val]
            ri, rv = ruletr_all[idx_fit], ruletr_all[idx_val]
            ai, oi = app_all[idx_fit], obs_all[idx_fit]
            st_i, ref_i = fit_scores(Xi, yi, ai, oi, seed + int(idx_val[0]))
            sc_i = predict_logistic(ref_i, Xi[np.minimum(inner_fit, len(Xi) - 1)]) if False else None
            # Use a 20% calibration block inside the inner-fit partition.
            inner_perm = np.random.default_rng(seed + int(idx_val[0])).permutation(len(idx_fit))
            n_ic = max(100, int(len(idx_fit) * 0.2))
            ic, ifit = inner_perm[:n_ic], inner_perm[n_ic:]
            stale_fold, ref_fold = fit_scores(Xi[ifit], yi[ifit], ai[ifit], oi[ifit], seed + int(idx_val[1]))
            pr_ic = predict_logistic(ref_fold, Xi[ic]) + BETAS[0] * ri[ic].astype(float) * (1 - predict_logistic(ref_fold, Xi[ic]))
            del pr_ic, st_i, ref_i, sc_i
            # Refit once more on the inner-fit block for both calibration and validation scores.
            stale_fold, ref_fold = fit_scores(Xi[ifit], yi[ifit], ai[ifit], oi[ifit], seed + int(idx_val[2]))
            pcal = predict_logistic(ref_fold, Xi[ic])
            pval = predict_logistic(ref_fold, Xv)
            for beta in BETAS:
                prc = pcal + beta * ri[ic].astype(float) * (1 - pcal)
                prv = pval + beta * rv.astype(float) * (1 - pval)
                for ratio in RATIOS:
                    thr = choose_threshold(prc, yi[ic], ratio)
                    dec = cap_decision(prv, thr)
                    c, _, _ = cost_of(yv, dec, ratio)
                    cv_cost[ratio][float(beta)].append(c)
                    cv_rows.append({"seed": seed, "ratio": ratio,
                                    "beta": float(beta), "cv_cost": c})

        selected = {}
        for ratio in RATIOS:
            means = {b: np.mean(v) for b, v in cv_cost[ratio].items()}
            selected[ratio] = min(means, key=means.get)

        # Outer evaluation, once per ratio.
        for ratio in RATIOS:
            beta = selected[ratio]
            p0c = sc
            p0t = st
            pct = p0t + beta * rulete.astype(float) * (1 - p0t)

            # Stage 1: oracle top-B on test at beta=0 (no calibration/estimation cost).
            cut_oracle = float(np.quantile(p0t, 1 - BUDGET))
            dec_oracle = p0t >= cut_oracle
            c_oracle, _, _ = cost_of(yte, dec_oracle, ratio)

            # Stage 2: top-B quantile fixed on calibration at beta=0.
            cut_calB = float(np.quantile(p0c, 1 - BUDGET))
            dec_frozen = p0t >= cut_calB
            c_frozen, _, _ = cost_of(yte, dec_frozen, ratio)
            dec_calB = cap_decision(p0t, cut_calB)
            c_calB, _, _ = cost_of(yte, dec_calB, ratio)

            # Stage 3: beta=0 with cost-optimised calibration threshold under cap.
            thr0 = choose_threshold(p0c, ycal, ratio)
            dec0 = cap_decision(p0t, thr0)
            c_calopt, _, _ = cost_of(yte, dec0, ratio)

            # Stage 4: nested selected beta, threshold selected only on outer calibration.
            prc = p0c + beta * rule_cal.astype(float) * (1 - p0c)
            thrb = choose_threshold(prc, ycal, ratio)
            decb = cap_decision(pct, thrb)
            c_nested, fn, fp = cost_of(yte, decb, ratio)

            # True test-label oracle: threshold chosen to minimise cost with
            # no volume constraint. This is the neutral reference for losses.
            best_oracle = np.inf
            for thr in np.quantile(p0t, np.linspace(0.0, 1.0, 501)):
                dec_or = p0t >= thr
                c_or, _, _ = cost_of(yte, dec_or, ratio)
                if c_or < best_oracle:
                    best_oracle = c_or
            c_oracle_abstain = float(best_oracle)

            rows.append({
                "seed": seed, "ratio": ratio, "selected_beta": beta,
                "oracle_topB_cost": c_oracle, "frozen_exact_cost": c_frozen, "calib_topB_cost": c_calB,
                "calib_opt_beta0_cost": c_calopt, "nested_cap_cost": c_nested,
                "oracle_abstain_cost": c_oracle_abstain,
                "volume_abstention_loss": c_oracle - c_oracle_abstain,
                "calibration_loss": c_calB - c_oracle,
                "threshold_loss": c_calopt - c_calB,
                "priority_weight_loss": c_nested - c_calopt,
                "total_loss": c_nested - c_oracle_abstain,
                "decline_nested": float(decb.mean()),
                "fn_nested": fn, "fp_nested": fp,
                "threshold_nested": thrb,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_nested_selection.csv", index=False)
    pd.DataFrame(cv_rows).to_csv(OUT / "nested_cv_curves.csv", index=False)
    g = df.groupby("ratio").agg(
        selected_beta_mode=("selected_beta", lambda x: x.mode().iloc[0]),
        selected_beta_mean=("selected_beta", "mean"),
        selected_beta_sd=("selected_beta", "std"),
        oracle=("oracle_topB_cost", "mean"), frozen_exact=("frozen_exact_cost", "mean"),
        calib_topB=("calib_topB_cost", "mean"),
        calib_opt=("calib_opt_beta0_cost", "mean"),
        nested=("nested_cap_cost", "mean"),
        oracle_abstain=("oracle_abstain_cost", "mean"),
        volume_abstention_loss=("volume_abstention_loss", "mean"),
        calibration_loss=("calibration_loss", "mean"),
        threshold_loss=("threshold_loss", "mean"),
        priority_weight_loss=("priority_weight_loss", "mean"),
        total_loss=("total_loss", "mean"),
        decline=("decline_nested", "mean"),
    ).reset_index()
    g.to_csv(OUT / "cost_nested_selection_summary.csv", index=False)
    payload = {"selection": "5-fold inner CV on training only",
               "evaluation": "outer test once per ratio",
               "oracle_reference": "test-label threshold minimising cost without volume constraint",
               "beta_grid_step": 0.01, "ratios": RATIOS,
               "summary": g.to_dict(orient="records")}
    (OUT / "cost_nested_selection.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
