#!/usr/bin/env python3
"""X2: displaced-precision profile and beta* for fixed-volume fusion."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    BUDGET, P_RATES, PRIMARY_P, RULE_COL, RULE_THRESHOLD,
    build_features, conflict_priority, fit_logistic, load_split,
    predict_logistic, top_budget,
)

OUT = ROOT / "results"
BETAS = np.round(np.arange(0.0, 0.2501, 0.005), 4)
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr, yte = train.y_true.to_numpy(int), test.y_true.to_numpy(int)
    rule_te = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    p_R = float(yte[rule_te].mean())

    rows = []
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_cal = max(200, int(len(train) * 0.20))
        cal_idx, fit_idx = perm[:n_cal], perm[n_cal:]
        dfit, dcal = train.iloc[fit_idx], train.iloc[cal_idx]
        Xfit, Xcal = Xtr[fit_idx], Xtr[cal_idx]
        app = dfit["approved"].to_numpy(bool)
        obs = dfit["observable"].to_numpy(bool)
        yfit = dfit["y_true"].to_numpy(int)
        rule_cal = dcal[RULE_COL].to_numpy(float) >= RULE_THRESHOLD

        candidates = np.where((~app) & obs)[0]
        samples = {}
        for p in P_RATES:
            samples[p] = np.array([], dtype=int) if p <= 0 else candidates[rng.random(len(candidates)) < p]
        idx = samples[PRIMARY_P]
        model = fit_logistic(np.vstack([Xfit[app], Xfit[idx]]),
                             np.concatenate([yfit[app], yfit[idx]]), CFG)
        sc = predict_logistic(model, Xcal)
        st = np.asarray(predict_logistic(model, Xte))
        d0 = top_budget(st, sc, BUDGET)
        tp0 = int(np.sum(yte & d0))

        for beta in BETAS:
            pc = conflict_priority(sc, rule_cal, beta)
            pt = conflict_priority(st, rule_te, beta)
            db = top_budget(pt, pc, BUDGET)
            disp = d0 & ~db
            added = db & ~d0
            k = int(disp.sum())
            ka = int(added.sum())
            p_disp = float(yte[disp].mean()) if k else np.nan
            p_add = float(yte[added].mean()) if ka else np.nan
            rows.append({
                "seed": seed, "beta": float(beta), "p_R": p_R,
                "p_disp": p_disp, "p_add": p_add,
                "k_displaced": k, "k_added": ka,
                "delta_tp": int(np.sum(yte & db) - tp0),
                "predicted_delta_tp": (ka * p_add - k * p_disp)
                if ka and k else np.nan,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "beta_star_profile.csv", index=False)
    g = df.groupby("beta").agg(p_disp=("p_disp", "mean"), p_add=("p_add", "mean"),
                               k=("k_displaced", "mean"), ka=("k_added", "mean"),
                               delta_tp=("delta_tp", "mean"),
                               predicted_delta_tp=("predicted_delta_tp", "mean"),
                               predicted_delta_tp_sd=("predicted_delta_tp", "std")).reset_index()
    g["predicted_delta_tp_se"] = g.predicted_delta_tp_sd / np.sqrt(20)
    crit = t.ppf(0.975, 19)
    g["predicted_delta_tp_lo"] = g.predicted_delta_tp - crit * g.predicted_delta_tp_se
    g["predicted_delta_tp_hi"] = g.predicted_delta_tp + crit * g.predicted_delta_tp_se
    g.to_csv(OUT / "beta_star_profile_summary.csv", index=False)
    cross = g[(g.predicted_delta_tp <= 0) & (g.beta > 0)]
    beta_star = float(cross.beta.min()) if len(cross) else None
    beta_profile_argmax = float(g.loc[g.predicted_delta_tp.idxmax(), "beta"])
    payload = {"p_R": p_R,
               "beta_star_definition": "min beta such that added-slot precision <= displaced-slot precision",
               "beta_star_crossing": beta_star,
               "beta_profile_argmax": beta_profile_argmax,
               "exact_grid_optimum": 0.05,
               "note": "beta* is a precision-profile boundary and does not depend on cFN/cFP."}
    (OUT / "beta_star_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(g[g.beta.isin([0.0, 0.01, 0.05, 0.1, 0.25])].to_string(index=False))


if __name__ == "__main__":
    main()
