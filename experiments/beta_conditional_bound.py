#!/usr/bin/env python3
"""B1/X2: beta-conditional upper bound for priority gain."""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    BUDGET, build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
BETAS = np.round(np.arange(0.005, 0.505, 0.005), 4)


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fit_scores(X, y, app, ob, rng):
    cand = np.where((~app) & ob)[0]
    idx = cand[rng.random(len(cand)) < 0.20] if len(cand) else cand
    stale = fit_logistic(X[app], y[app], CFG)
    ref = fit_logistic(np.vstack([X[app], X[idx]]), np.concatenate([y[app], y[idx]]), CFG)
    return stale, ref


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    rtr = tr.worst_dpd_6m.to_numpy(float) >= 2
    rte = te.worst_dpd_6m.to_numpy(float) >= 2
    abstain_cost = float(938 / len(yte))
    n_rule = int(rte.sum())
    p_R = float(yte[rte].mean())
    p_disp = float(yte[(~rte) & (np.asarray(predict_logistic(fit_logistic(Xtr[app], ytr[app], CFG), Xte)) >= np.quantile(np.asarray(predict_logistic(fit_logistic(Xtr[app], ytr[app], CFG), Xte)), 0.85))].mean())
    fixed_tp = min(n_rule, int(BUDGET * len(yte))) * (p_R - p_disp)
    fixed_cost = 2 * fixed_tp / len(yte)

    accum = {float(b): {"bound": [], "obs": [], "k": [], "pa_hi": [], "pd_lo": []} for b in BETAS}
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(tr))
        n_cal = max(200, int(len(tr) * 0.2))
        cal, fit = perm[:n_cal], perm[n_cal:]
        ob = tr.observable.to_numpy(bool)
        _, model = fit_scores(Xtr[fit], ytr[fit], app[fit], ob[fit], rng)
        s_all = np.asarray(predict_logistic(model, Xtr))
        st = np.asarray(predict_logistic(model, Xte))
        cut_s = float(np.quantile(s_all, 1 - BUDGET))
        d0 = st >= cut_s
        for beta in BETAS:
            p_all = s_all + beta * rtr.astype(float) * (1 - s_all)
            pt = st + beta * rte.astype(float) * (1 - st)
            cut_pc = float(np.quantile(p_all, 1 - BUDGET))
            db = pt >= cut_pc
            add, disp = db & ~d0, d0 & ~db
            ac = rtr & (p_all >= cut_pc) & (s_all < cut_s)
            dc = (~rtr) & (s_all >= cut_s) & (p_all < cut_pc)
            _, pa_hi = wilson(int(ytr[ac].sum()), int(ac.sum()), z=1.96)
            pd_lo, _ = wilson(int(ytr[dc].sum()), int(dc.sum()), z=1.96)
            obs = int(yte[add].sum() - yte[disp].sum())
            k_exact = int(add.sum())
            bound = float(k_exact * (pa_hi - pd_lo))
            acc = accum[float(beta)]
            acc["bound"].append(bound); acc["obs"].append(obs)
            acc["k"].append(k_exact); acc["pa_hi"].append(pa_hi); acc["pd_lo"].append(pd_lo)
            acc.setdefault("kd", []).append(k_exact)

    rows = []
    for beta, acc in accum.items():
        bound = float(np.mean(acc["bound"])); obs = float(np.mean(acc["obs"]))
        rows.append({
            "beta": beta, "k_add": float(np.mean(acc["k"])),
            "p_add_hi": float(np.mean(acc["pa_hi"])),
            "p_disp_lo": float(np.mean(acc["pd_lo"])),
            "bound_tp": bound, "observed_tp": obs,
            "bound_cost_lambda1": 2 * bound / len(yte),
            "bound_pct_abstain": 2 * bound / len(yte) / abstain_cost,
            "bound_over_observed": float(bound / obs) if abs(obs) > 1e-9 else np.nan,
            "observed_cost_lambda1": 2 * obs / len(yte),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "beta_conditional_bound.csv", index=False)

    payload = {
        "fixed_bound_tp": 30.713339640491974,
        "fixed_bound_cost_lambda1": 0.019746,
        "fixed_bound_pct_abstain": 0.1997,
        "corrected_statement": "The fixed bound is about 20 percent of abstention cost, not 2 percent.",
        "beta_conditional_bound_at_0_05": df[df.beta == 0.05].to_dict(orient="records")[0],
        "n_rule_train": n_rule, "p_R": p_R, "p_disp": p_disp,
    }
    (OUT / "beta_conditional_bound.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(df.beta, df.bound_tp, color="#C00000", label="beta-conditional bound")
    ax.plot(df.beta, df.observed_tp, color="#1F4E79", label="observed TP gain")
    ax.axhline(fixed_tp, color="grey", ls="--", label="old fixed bound")
    ax.set_xlabel("beta"); ax.set_ylabel("true-positive gain")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig19_beta_bound.png", dpi=200)
    plt.close(fig)
    print(json.dumps(payload, indent=2))
    print(df[df.beta.isin([0.005, 0.01, 0.05, 0.1, 0.25, 0.5])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
