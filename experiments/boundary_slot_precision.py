#!/usr/bin/env python3
"""B3/X2: precision on the same moved boundary slots, not the rule-priority union."""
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
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
BETAS = [0.005, 0.01, 0.05, 0.1, 0.25, 0.5]
BUDGET = 0.15


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool); ob = tr.observable.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    rtr = tr.worst_dpd_6m.to_numpy(float) >= 2
    rte = te.worst_dpd_6m.to_numpy(float) >= 2

    rows = []
    for beta in BETAS:
        pa_cal, pd_cal, pa_test, pd_test, ka, kd, obs, gaps = [], [], [], [], [], [], [], []
        for seed in range(1, 21):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(tr)); cal, fit = perm[:1906], perm[1906:]
            cand = np.where((~app[fit]) & ob[fit])[0]
            idx = cand[rng.random(len(cand)) < 0.2]
            model = fit_logistic(np.vstack([Xtr[fit][app[fit]], Xtr[fit][idx]]),
                                 np.concatenate([ytr[fit][app[fit]], ytr[fit][idx]]), CFG)
            s_cal = np.asarray(predict_logistic(model, Xtr[cal]))
            s_te = np.asarray(predict_logistic(model, Xte))
            cut_s = np.quantile(s_cal, 1 - BUDGET)
            d0 = s_te >= cut_s
            pc = s_cal + beta * rtr[cal] * (1 - s_cal)
            pt = s_te + beta * rte * (1 - s_te)
            cut_pc = np.quantile(pc, 1 - BUDGET)
            db = pt >= cut_pc
            add, disp = db & ~d0, d0 & ~db
            ac = rtr[cal] & (pc >= cut_pc) & (s_cal < cut_s)
            dc = (~rtr[cal]) & (s_cal >= cut_s) & (pc < cut_pc)
            if ac.any(): pa_cal.append(ytr[cal][ac].mean())
            if dc.any(): pd_cal.append(ytr[cal][dc].mean())
            if add.any(): pa_test.append(yte[add].mean())
            if disp.any(): pd_test.append(yte[disp].mean())
            ka.append(add.sum()); kd.append(disp.sum())
            obs.append(yte[add].sum() - yte[disp].sum())
            gaps.append((yte[add].mean() if add.any() else np.nan) - (yte[disp].mean() if disp.any() else np.nan))
        p_add_c = float(np.nanmean(pa_cal)); p_disp_c = float(np.nanmean(pd_cal))
        p_add_t = float(np.nanmean(pa_test)); p_disp_t = float(np.nanmean(pd_test))
        gap_arr = np.asarray(gaps, dtype=float); gap_arr = gap_arr[np.isfinite(gap_arr)]
        obs_arr = np.asarray(obs, dtype=float)
        gap_se = float(gap_arr.std(ddof=1) / np.sqrt(len(gap_arr))) if len(gap_arr) > 1 else np.nan
        obs_se = float(obs_arr.std(ddof=1) / np.sqrt(len(obs_arr)))
        k = float(np.mean(ka))
        rows.append({"beta": beta, "k_add_mean": k, "k_disp_mean": float(np.mean(kd)),
                     "p_add_cal_moved": p_add_c, "p_disp_cal_moved": p_disp_c,
                     "cal_gap": p_add_c - p_disp_c, "bound_tp": k * max(0, p_add_c - p_disp_c),
                     "p_add_test_moved": p_add_t, "p_disp_test_moved": p_disp_t,
                     "test_gap": p_add_t - p_disp_t, "gap_se_seed": gap_se,
                     "gap_ci_lo": float(p_add_t - p_disp_t - 1.96 * gap_se),
                     "gap_ci_hi": float(p_add_t - p_disp_t + 1.96 * gap_se),
                     "observed_tp": float(np.mean(obs)), "observed_se": obs_se,
                     "observed_ci_lo": float(np.mean(obs) - 1.96 * obs_se),
                     "observed_ci_hi": float(np.mean(obs) + 1.96 * obs_se)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "boundary_slot_precision.csv", index=False)
    (OUT / "boundary_slot_precision.json").write_text(json.dumps({"rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
