#!/usr/bin/env python3
"""Third-round cost instrument: budget cap, decomposition, binding, argmin set,
type-heterogeneous false-negative costs.

The cap is enforced on the evaluation split as well as the calibration split.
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
from run_realdata_validation import (  # noqa: E402
    BUDGET, RULE_COL, RULE_THRESHOLD, build_features, fit_logistic,
    load_split, predict_logistic,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
RATIOS = [1, 2, 5, 10, 20, 50, 100]
LAMBDAS = [1, 2, 5, 10]
BETAS = np.round(np.arange(0.0, 0.2501, 0.005), 4)


def cap_decision(priority: np.ndarray, threshold: float, budget: float = BUDGET) -> np.ndarray:
    above = priority >= threshold
    cap_n = int(np.floor(budget * len(priority)))
    if above.sum() <= cap_n:
        return above
    idx = np.where(above)[0]
    chosen = idx[np.argsort(-priority[idx], kind="mergesort")[:cap_n]]
    dec = np.zeros(len(priority), dtype=bool)
    dec[chosen] = True
    return dec


def main() -> None:
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    yte = test["y_true"].to_numpy(int)
    rule_te = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    nte = len(yte)

    rows = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        ncal = max(200, int(len(train) * 0.20))
        cal, fit = perm[:ncal], perm[ncal:]
        dfit, dcal = train.iloc[fit], train.iloc[cal]
        Xfit, Xcal = Xtr[fit], Xtr[cal]
        app = dfit["approved"].to_numpy(bool)
        obs = dfit["observable"].to_numpy(bool)
        yfit = dfit["y_true"].to_numpy(int)
        ycal = dcal["y_true"].to_numpy(int)
        rule_cal = dcal[RULE_COL].to_numpy(float) >= RULE_THRESHOLD

        cfg = {"standardize": True, "iterations": 8, "l2": 1e-4}
        stale = fit_logistic(Xfit[app], yfit[app], cfg)
        sc = predict_logistic(stale, Xcal)
        st = predict_logistic(stale, Xte)
        cut = float(np.quantile(sc[dcal["approved"].to_numpy(bool)], 0.85))
        blind_cal = (ycal == 1) & (~rule_cal) & (sc <= cut)
        blind_te = (yte == 1) & (~rule_te) & (st <= cut)

        cand = np.where((~app) & obs)[0]
        idx = cand[rng.random(len(cand)) < 0.20]
        ref = fit_logistic(np.vstack([Xfit[app], Xfit[idx]]),
                           np.concatenate([yfit[app], yfit[idx]]), cfg)
        rc, rt = predict_logistic(ref, Xcal), predict_logistic(ref, Xte)

        for beta in BETAS:
            pc = sc + beta * rule_cal.astype(float) * (1 - sc)
            pt = st + beta * rule_te.astype(float) * (1 - st)
            for ratio in RATIOS:
                for lam in LAMBDAS:
                    best_u, best_thr = -np.inf, np.inf
                    for thr in np.quantile(pc, np.linspace(0.50, 0.999, 180)):
                        dc = cap_decision(pc, thr)
                        fn = np.sum(ycal & ~dc) + (lam - 1) * np.sum(blind_cal & ~dc)
                        fp = np.sum((1 - ycal) & dc)
                        u = -(ratio * fn + fp)
                        if u > best_u:
                            best_u, best_thr = u, thr
                    dte = cap_decision(pt, best_thr)
                    cap_applied = bool((pt >= best_thr).sum() > int(np.floor(BUDGET * nte)))
                    fn_te = np.sum(yte & ~dte) / nte
                    fn_blind_te = np.sum(blind_te & ~dte) / nte
                    fp_te = np.sum((1 - yte) & dte) / nte
                    rows.append({
                        "seed": seed, "ratio": ratio, "lambda": lam, "beta": float(beta),
                        "threshold": float(best_thr),
                        "declined_fraction": float(dte.mean()),
                        "cap_applied": cap_applied,
                        "fn_rate": float(fn_te), "fn_blind_rate": float(fn_blind_te),
                        "fp_rate": float(fp_te),
                        "cost": ratio * (fn_te + (lam - 1) * fn_blind_te) + fp_te,
                        "recall": float(dte[yte == 1].mean()),
                        "blind_recall": float(dte[blind_te].mean()) if blind_te.any() else np.nan,
                        "p_rule_given_blind": float(rule_te[blind_te].mean()) if blind_te.any() else np.nan,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_identified_v2.csv", index=False)

    # Exact-budget frozen baseline from main result file.
    rd = pd.read_csv(PARENT / "results" / "realdata_results.csv")
    s7 = rd[rd.system == "S7_fusion_beta0.0"].iloc[0]
    n_pos, n_blind = 938, int(s7.n_blind)
    exact = {}
    for ratio in RATIOS:
        for lam in LAMBDAS:
            fn = n_pos * (1 - s7.recall_overall) / nte
            fnb = n_blind * (1 - s7.recall_blind) / nte
            fp = (nte - n_pos) * s7.benign_fpr / nte
            exact[(ratio, lam)] = ratio * (fn + (lam - 1) * fnb) + fp

    summary = []
    for (ratio, lam), d in df.groupby(["ratio", "lambda"]):
        g = d.groupby("beta").agg(cost=("cost", "mean"), se=("cost", "sem")).reset_index()
        mincost = g.cost.min()
        minse = float(g.loc[g.cost.idxmin(), "se"])
        argmin_set = g.loc[g.cost <= mincost + minse, "beta"].tolist()
        best = float(g.loc[g.cost.idxmin(), "beta"])
        b0 = float(g.loc[g.beta == 0.0, "cost"].iloc[0])
        bestcost = float(mincost)
        d_best = d[d.beta == best]
        seed_best = d.loc[d.groupby("seed").cost.idxmin(), "beta"]
        summary.append({
            "ratio": ratio, "lambda": lam, "best_beta": best,
            "argmin_1se_set": [float(x) for x in argmin_set],
            "argmin_1se_width": max(argmin_set) - min(argmin_set),
            "seed_argmin_mode": float(seed_best.mode().iloc[0]),
            "seed_argmin_stability": float((seed_best == best).mean()),
            "exact_cost": float(exact[(ratio, lam)]),
            "cap_beta0_cost": b0, "cap_best_cost": bestcost,
            "threshold_gain": float(exact[(ratio, lam)] - b0),
            "beta_gain": float(b0 - bestcost),
            "total_gain": float(exact[(ratio, lam)] - bestcost),
            "cap_applied_at_best": bool(d_best.cap_applied.mean() > 0.5),
            "declined_fraction_at_best": float(d_best.declined_fraction.mean()),
            "threshold_at_best": float(d_best.threshold.mean()),
            "p_rule_given_blind": float(d_best.p_rule_given_blind.mean()),
        })
    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT / "cost_identified_v2_summary.csv", index=False)
    (OUT / "cost_identified_v2.json").write_text(
        json.dumps({"budget_cap": BUDGET, "ratios": RATIOS, "lambdas": LAMBDAS,
                    "beta_grid_step": 0.005, "summary": summary}, indent=2), encoding="utf-8")
    print(sdf[["ratio", "lambda", "best_beta", "argmin_1se_width",
               "cap_applied_at_best", "declined_fraction_at_best",
               "threshold_gain", "beta_gain"]].to_string(index=False))


if __name__ == "__main__":
    main()
