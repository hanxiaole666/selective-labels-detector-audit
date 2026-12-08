#!/usr/bin/env python3
"""X3: greedy rule ladder ranked by calibration-side marginal precision."""
from __future__ import annotations

import json
import sys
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
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
BUDGET = 0.15
BETA = 0.05
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def rule_fire(df):
    return pd.DataFrame({
        "R1_dpd6_ge2": df.worst_dpd_6m.to_numpy(float) >= 2,
        "R2_dpd3_ge1": df.worst_dpd_3m.to_numpy(float) >= 1,
        "R3_util_ge0p8": df.util_avg_6m.to_numpy(float) >= 0.8,
        "R4_delinq12_ge2": df.n_delinq_12m.to_numpy(float) >= 2,
        "R5_inq6_ge3": df.inq_6m.to_numpy(float) >= 3,
        "R6_trend_gt0p1": df.util_trend_6m.to_numpy(float) > 0.1,
    })


def top_budget(p):
    return p >= np.quantile(p, 1 - BUDGET)


def priority(score, rule_union):
    return score + BETA * rule_union.astype(float) * (1 - score)


def main():
    train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(train)
    Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
    ytr, yte = train.y_true.to_numpy(int), test.y_true.to_numpy(int)
    app = train.approved.to_numpy(bool)
    rtr, rte = rule_fire(train), rule_fire(test)
    names = list(rtr.columns)

    rows, selection = [], []
    contribs = {i: [] for i in range(1, len(names) + 1)}
    for seed in range(1, 21):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train))
        n_cal = max(200, int(len(train) * 0.2))
        cal, fit = perm[:n_cal], perm[n_cal:]
        model = fit_logistic(Xtr[fit][app[fit]], ytr[fit][app[fit]], CFG)
        sc = np.asarray(predict_logistic(model, Xtr[cal]))
        st = np.asarray(predict_logistic(model, Xte))
        ycal, ytest = ytr[cal], yte

        selected = []
        for step in range(len(names)):
            best_name, best_gain, best_union = None, -np.inf, None
            for name in names:
                if name in selected:
                    continue
                trial = selected + [name]
                uc = rtr.iloc[cal][trial].any(axis=1).to_numpy()
                ut = rte[trial].any(axis=1).to_numpy()
                pc = priority(sc, uc)
                pt = priority(st, ut)
                d0c, dpc = top_budget(sc), top_budget(pc)
                acal, dcal = dpc & ~d0c, d0c & ~dpc
                p_add = ycal[acal].mean() if acal.any() else np.nan
                p_disp = ycal[dcal].mean() if dcal.any() else np.nan
                gain = (p_add - p_disp) if not (np.isnan(p_add) or np.isnan(p_disp)) else -np.inf
                if gain > best_gain:
                    best_name, best_gain, best_union = name, gain, (pc, pt, acal, dcal)
            selected.append(best_name)
            selection.append({"seed": seed, "step": step + 1, "rule": best_name,
                              "marginal_gain": best_gain})
            pc, pt, acal, dcal = best_union
            d0t = top_budget(st)
            dpt = top_budget(pt)
            atest, dtest = dpt & ~d0t, d0t & ~dpt
            contrib = np.zeros(len(ytest), dtype=float)
            contrib[atest] += 1.0
            contrib[dtest] -= 1.0
            contribs[step + 1].append(contrib)
            delta = int(contrib.sum())
            rows.append({"seed": seed, "step": step + 1, "rule": best_name,
                         "marginal_gain_cal": best_gain,
                         "test_delta_tp": delta, "n_rules": len(selected),
                         "rules": "+".join(selected)})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rule_ladder.csv", index=False)
    pd.DataFrame(selection).to_csv(OUT / "rule_ladder_selection.csv", index=False)
    g = df.groupby("step").agg(
        seed_mean=("test_delta_tp", "mean"),
        test_delta_tp_sd=("test_delta_tp", "std"),
        marginal_gain=("marginal_gain_cal", "mean")).reset_index()
    g["pooled_row_mean"] = [float(np.mean(contribs[i], axis=0).sum()) for i in sorted(contribs)]
    g["test_delta_tp_mean"] = g.seed_mean
    g["test_delta_tp_se"] = g.test_delta_tp_sd / np.sqrt(20)
    g["lo"] = g.test_delta_tp_mean - 1.96 * g.test_delta_tp_se
    g["hi"] = g.test_delta_tp_mean + 1.96 * g.test_delta_tp_se
    rng = np.random.default_rng(42)
    n_rows = len(ytest)
    row_lo, row_hi, stop = [], [], []
    for step in sorted(contribs):
        mean_contrib = np.mean(contribs[step], axis=0)
        boots = np.array([mean_contrib[rng.integers(0, n_rows, n_rows)].sum() for _ in range(1000)])
        lo, hi = np.quantile(boots, [0.025, 0.975])
        row_lo.append(lo); row_hi.append(hi)
        mg = float(g.loc[g.step == step, "marginal_gain"].iloc[0])
        stop.append(bool((mg < 0.01) or (lo <= 0 <= hi)))
    g["row_lo"] = row_lo; g["row_hi"] = row_hi; g["stop"] = stop
    g.to_csv(OUT / "rule_ladder_summary.csv", index=False)
    freq = pd.DataFrame(selection).groupby(["step", "rule"]).size().rename("n").reset_index()
    freq.to_csv(OUT / "rule_ladder_frequency.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(g.step, g.test_delta_tp_mean, yerr=1.96 * g.test_delta_tp_se,
                fmt="o-", color="#1F4E79", capsize=3)
    ax.axhline(0, color="grey", lw=1)
    ax.set_xlabel("Greedy ladder step"); ax.set_ylabel("Test delta TP vs score-only")
    ax.set_title("Rule ladder with 95% seed SE bands"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig17_rule_ladder.png", dpi=200)
    plt.close(fig)

    payload = {"n_steps": len(g), "selected_rules_by_step": freq.to_dict(orient="records"),
               "summary": g.to_dict(orient="records")}
    (OUT / "rule_ladder.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(g.round(3).to_string(index=False))
    print(freq.to_string(index=False))


if __name__ == "__main__":
    main()
