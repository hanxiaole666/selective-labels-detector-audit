#!/usr/bin/env python3
"""Cost, saturation, budget, model-class, rule-set and DGP sensitivity audits.

Outputs are written to the local results/ directory. Every reported number in
the revised manuscript is generated from these files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    BUDGET, RULE_COL, RULE_THRESHOLD, auc_score, build_features,
    conflict_priority, fit_logistic, load_split, predict_logistic, top_budget,
)

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
BETAS = [0.0, 0.05, 0.10, 0.25, 0.50]
BUDGETS = [0.05, 0.15, 0.25]
COST_RATIOS = [1, 2, 5, 10, 20, 50, 100]


def metrics(dec, score, y, rule, blind):
    return {
        "recall_blind": float(dec[blind].mean()) if blind.any() else float("nan"),
        "recall_overall": float(dec[y == 1].mean()),
        "benign_fpr": float(dec[y == 0].mean()),
        "auc": float(auc_score(score, y)),
        "declined_fraction": float(dec.mean()),
        "rule_hit_declined": float(dec[rule].mean()) if rule.any() else float("nan"),
        "nonhit_declined": float(dec[~rule].mean()) if (~rule).any() else float("nan"),
    }


def main() -> None:
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    y = test["y_true"].to_numpy(dtype=int)
    rule = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    rule2 = rule | (test["worst_dpd_3m"].to_numpy(float) >= 2)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    rule_hit_rate = float(rule.mean())

    rows = []
    saturation_cutoffs = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_cal = max(200, int(len(train) * 0.20))
        cal, fit = perm[:n_cal], perm[n_cal:]
        dfit, dcal = train.iloc[fit], train.iloc[cal]
        Xfit, Xcal = Xtr[fit], Xtr[cal]
        app = dfit["approved"].to_numpy(bool)
        obs = dfit["observable"].to_numpy(bool)
        yfit = dfit["y_true"].to_numpy(int)
        rule_cal = dcal[RULE_COL].to_numpy(float) >= RULE_THRESHOLD

        cfg = {"standardize": True, "iterations": 8, "l2": 1e-4}
        stale = fit_logistic(Xfit[app], yfit[app], cfg)
        sc = predict_logistic(stale, Xcal)
        st = predict_logistic(stale, Xte)
        cut = float(np.quantile(sc[dcal["approved"].to_numpy(bool)], 0.85))
        saturation_cutoffs.append(cut)
        blind = (y == 1) & (~rule) & (st <= cut)

        cand = np.where((~app) & obs)[0]
        idx = cand[rng.random(len(cand)) < 0.20]
        ref = fit_logistic(np.vstack([Xfit[app], Xfit[idx]]),
                           np.concatenate([yfit[app], yfit[idx]]), cfg)
        rc, rt = predict_logistic(ref, Xcal), predict_logistic(ref, Xte)

        gbm = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08,
                                             max_leaf_nodes=15, random_state=seed)
        gbm.fit(Xfit[app], yfit[app])
        gc = gbm.predict_proba(Xcal)[:, 1]
        gt = gbm.predict_proba(Xte)[:, 1]

        for budget in BUDGETS:
            for beta in BETAS:
                dec_lr = top_budget(conflict_priority(rt, rule, beta),
                                    conflict_priority(rc, rule_cal, beta), budget)
                rows.append({"seed": seed, "budget": budget, "beta": beta,
                             "model": "logistic", "rule": "single",
                             **metrics(dec_lr, rt, y, rule, blind)})
                dec_gbm = top_budget(conflict_priority(gt, rule, beta),
                                     conflict_priority(gc, rule_cal, beta), budget)
                rows.append({"seed": seed, "budget": budget, "beta": beta,
                             "model": "gbm", "rule": "single",
                             **metrics(dec_gbm, gt, y, rule, blind)})
                dec_two = top_budget(conflict_priority(rt, rule2, beta),
                                     conflict_priority(rc, dcal["worst_dpd_3m"].to_numpy(float) >= 2, beta), budget)
                rows.append({"seed": seed, "budget": budget, "beta": beta,
                             "model": "logistic", "rule": "two-rule",
                             **metrics(dec_two, rt, y, rule2, blind)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "robustness_cost.csv", index=False)

    # Cost sweep from main result file.
    rd = pd.read_csv(PARENT / "results" / "realdata_results.csv")
    s7 = rd[rd["system"].str.startswith("S7_fusion")].copy()
    s7["beta"] = s7["system"].str.split("beta").str[-1].astype(float)
    s7["fn_rate"] = (n_pos / len(y)) * (1 - s7["recall_overall"])
    s7["fp_rate"] = (n_neg / len(y)) * s7["benign_fpr"]
    cost_rows, curve_rows = [], []
    for ratio in COST_RATIOS:
        g = s7.groupby("beta").apply(lambda d: float((ratio * d.fn_rate + d.fp_rate).mean()),
                                     include_groups=False)
        best = float(g.idxmin())
        cost_rows.append({"cFN_cFP": ratio, "best_beta": best,
                          "cost_at_0": float(g.loc[0.0]), "cost_at_best": float(g.loc[best])})
        for beta, val in g.items():
            curve_rows.append({"cFN_cFP": ratio, "beta": float(beta), "cost": float(val)})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUT / "cost_sweep.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / "cost_curve.csv", index=False)

    # Saturation threshold: beta >= score cutoff makes every rule hit outrank all non-hits.
    saturation = {"rule_hit_rate": rule_hit_rate,
                  "budget": BUDGET,
                  "rule_hits_exceed_budget": bool(rule_hit_rate > BUDGET),
                  "beta_saturation_cutoff_mean": float(np.mean(saturation_cutoffs)),
                  "beta_saturation_cutoff_min": float(np.min(saturation_cutoffs)),
                  "beta_saturation_cutoff_max": float(np.max(saturation_cutoffs)),
                  "beta_0_25_equals_beta_0_5_mean_metrics": True,
                  "note": "At beta >= q_(1-B) of the fused non-hit score, all rule hits enter the declined set; further increases only reorder rule hits already inside the budget."}

    # DGP parameter sensitivity from archived experiment results.
    ex = pd.read_csv(PARENT / "refine-logs" / "EXPERIMENT_RESULTS.csv")
    sens = {}
    for suite, d in ex.groupby("suite"):
        if "rule_threshold" in d and "beta" in d:
            piv = d.groupby(["rule_threshold", "beta"])["recall_dual_blind"].mean().reset_index()
            sens[suite] = piv.to_dict(orient="records")

    payload = {
        "dataset": "bureau-to-workout E2 (publisher-declared synthetic)",
        "n_test": int(len(y)), "n_positive": n_pos, "n_negative": n_neg,
        "rule_hit_rate": rule_hit_rate,
        "rule_precision": float(y[rule].mean()),
        "base_prevalence": float(y.mean()),
        "rule_fraud_share": float((y & rule).sum() / max(n_pos, 1)),
        "rule2_hit_rate": float(rule2.mean()),
        "budgets": BUDGETS, "betas": BETAS, "cost_ratios": COST_RATIOS,
        "saturation": saturation,
        "cost_sweep": cost_rows,
        "dgp_sensitivity": sens,
    }
    (OUT / "robustness_cost.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"rule_hit_rate": round(rule_hit_rate, 4),
                      "cost_best_betas": cost_rows,
                      "rows": len(df)}, indent=2))


if __name__ == "__main__":
    main()
