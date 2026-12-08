#!/usr/bin/env python3
"""Identified cost analysis under a budget cap and joint threshold optimisation.

The previous fixed-budget analysis was algebraically degenerate: with exactly
B*n declines, FP and FN move one-for-one and cost differences depend only on
total TP, not on cFN/cFP. This script instead treats B as an upper bound and
optimises the decision threshold jointly with beta on the calibration fold.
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
BETAS = np.round(np.arange(0.0, 0.2501, 0.005), 4)
BETAS = np.unique(np.concatenate([BETAS, [0.50]]))


def utility(y, dec, ratio):
    tp = float(np.sum(y & dec))
    fp = float(np.sum((1 - y) & dec))
    return ratio * tp - fp


def main() -> None:
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    yte = test["y_true"].to_numpy(int)
    rule_te = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD
    nte = len(yte)

    rows, sat_rows = [], []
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
        cand = np.where((~app) & obs)[0]
        idx = cand[rng.random(len(cand)) < 0.20]
        ref = fit_logistic(np.vstack([Xfit[app], Xfit[idx]]),
                           np.concatenate([yfit[app], yfit[idx]]), cfg)
        rc, rt = predict_logistic(ref, Xcal), predict_logistic(ref, Xte)

        for beta in BETAS:
            pc = sc + beta * rule_cal.astype(float) * (1 - sc)
            pt = st + beta * rule_te.astype(float) * (1 - st)
            qsat = float(np.quantile(pc, 1 - BUDGET))
            sat_rows.append({"seed": seed, "beta": float(beta),
                             "q_pi": qsat, "saturated": bool(beta >= qsat)})
            for ratio in RATIOS:
                best_u, best_thr = -np.inf, np.inf
                for thr in np.quantile(pc, np.linspace(0.50, 0.999, 180)):
                    dcal_dec = pc >= thr
                    if dcal_dec.mean() > BUDGET + 1e-12:
                        continue
                    u = utility(ycal, dcal_dec, ratio)
                    if u > best_u:
                        best_u, best_thr = u, thr
                dte = pt >= best_thr
                fn = float(np.mean(yte & ~dte))
                fp = float(np.mean((1 - yte) & dte))
                rows.append({"seed": seed, "ratio": ratio, "beta": float(beta),
                             "threshold": float(best_thr),
                             "declined_fraction": float(dte.mean()),
                             "fn_rate": fn, "fp_rate": fp,
                             "cost": ratio * fn + fp,
                             "recall": float(dte[yte == 1].mean()),
                             "fpr": float(dte[yte == 0].mean())})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_identified.csv", index=False)
    sat = pd.DataFrame(sat_rows)
    sat.to_csv(OUT / "saturation_fixedpoint.csv", index=False)

    # Choose beta by mean cost for each ratio, and bootstrap paired cost difference.
    summary = []
    for ratio, d in df.groupby("ratio"):
        by_beta = d.groupby("beta").cost.mean()
        best = float(by_beta.idxmin())
        zero = float(by_beta.loc[0.0])
        bestv = float(by_beta.loc[best])
        d0 = df[(df.ratio == ratio) & (df.beta == 0.0)].set_index("seed").cost
        db = df[(df.ratio == ratio) & (df.beta == best)].set_index("seed").cost
        diff = (db - d0).to_numpy()
        rng = np.random.default_rng(9000 + ratio)
        boot = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(1000)])
        summary.append({"ratio": ratio, "best_beta": best, "cost_at_0": zero,
                        "cost_at_best": bestv, "relative_reduction": (zero - bestv) / zero,
                        "diff_ci_low": float(np.quantile(boot, 0.025)),
                        "diff_ci_high": float(np.quantile(boot, 0.975))})
    pd.DataFrame(summary).to_csv(OUT / "cost_identified_summary.csv", index=False)

    sat_summary = sat.groupby("beta").saturated.mean().reset_index()
    first_sat = float(sat_summary.loc[sat_summary.saturated > 0.5, "beta"].min())
    payload = {"budget": BUDGET, "budget_is_upper_bound": True,
               "betas": [float(b) for b in BETAS], "ratios": RATIOS,
               "first_beta_saturated_majority": first_sat,
               "summary": summary}
    (OUT / "cost_identified.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
