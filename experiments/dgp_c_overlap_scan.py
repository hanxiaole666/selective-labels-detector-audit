#!/usr/bin/env python3
"""Pre-registered DGP-C overlap scan: from orthogonal blind geometry to overlap."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
CONFIG = ROOT / "results" / "dgp_c_scan_config.json"
sys.path.insert(0, str(PARENT / "experiments"))
from run_simulation import auc_score, fit_logistic, predict_logistic  # noqa: E402

OUT = ROOT / "results"


def generate(rng, shift, n):
    names = ["benign", "m_visible", "r_visible", "blind"]
    probs = [0.92, 0.03, 0.03, 0.02]
    types = rng.choice(4, size=n, p=probs)
    means = {"benign": [0, 0, 0], "m_visible": [2.1, 0, 0],
             "r_visible": [0, 2.4, 0], "blind": [0.45, shift, 0]}
    sds = {"benign": [1, 1, 1], "m_visible": [0.7, 0.8, 0.8],
           "r_visible": [0.8, 0.5, 0.8], "blind": [0.3, 0.3, 0.3]}
    X = np.empty((n, 3))
    for i, name in enumerate(names):
        m = types == i
        X[m] = rng.normal(means[name], sds[name], size=(int(m.sum()), 3))
    y = np.array([t in (1, 2, 3) for t in types], dtype=int)
    return X, y, np.array(names)[types]


def main() -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = []
    for shift in cfg["blind_x2_shift_grid"]:
        for seed in range(1, cfg["seeds"] + 1):
            rng = np.random.default_rng(seed)
            X, y, types = generate(rng, shift, cfg["n_per_seed"])
            perm = rng.permutation(cfg["n_per_seed"])
            ntr, ncal = int(0.5 * cfg["n_per_seed"]), int(0.2 * cfg["n_per_seed"])
            tr, cal, te = perm[:ntr], perm[ntr:ntr+ncal], perm[ntr+ncal:]
            rule_cal = X[cal, 1] > 1.3
            rule_te = X[te, 1] > 1.3
            cfg_lr = {"standardize": True, "iterations": 8, "l2": 1e-4}
            stale = fit_logistic(X[cal][~rule_cal], y[cal][~rule_cal], cfg_lr)
            st = predict_logistic(stale, X[te])
            benign = X[cal][y[cal] == 0]
            mu, sd = benign.mean(axis=0), benign.std(axis=0) + 1e-8
            dist_cal = np.linalg.norm((X[cal] - mu) / sd, axis=1)
            dist_te = np.linalg.norm((X[te] - mu) / sd, axis=1)

            for q in cfg["anomaly_percentile_grid"]:
                qcut = float(np.quantile(dist_cal[y[cal] == 0], q / 100))
                blind = (y[te] == 1) & (~rule_te) & (dist_te <= qcut)
                overlap = float(rule_te[types[te] == "blind"].mean())
                for beta in cfg["betas"]:
                    pte = st + beta * rule_te.astype(float) * (1 - st)
                    cut = float(np.quantile(
                        predict_logistic(stale, X[cal]) + beta * rule_cal.astype(float)
                        * (1 - predict_logistic(stale, X[cal])), 0.85))
                    dec = pte >= cut
                    rows.append({"shift": shift, "seed": seed, "q": q, "beta": beta,
                                 "overlap": overlap,
                                 "rule_hit_rate": float(rule_te.mean()),
                                 "rule_precision": float(y[te][rule_te].mean()),
                                 "n_blind": int(blind.sum()),
                                 "n_nominal_blind": int((types[te] == "blind").sum()),
                                 "blind_recall": float(dec[blind].mean()) if blind.any() else np.nan,
                                 "nominal_blind_recall": float(dec[types[te] == "blind"].mean()),
                                 "fpr": float(dec[y[te] == 0].mean()),
                                 "overall_recall": float(dec[y[te] == 1].mean()),
                                 "auc": auc_score(st, y[te])})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dgp_c_overlap_scan.csv", index=False)
    g = df.groupby(["shift", "q", "beta"]).agg(blind=("blind_recall", "mean"),
                                                nominal=("nominal_blind_recall", "mean"),
                                                overall=("overall_recall", "mean"),
                                                overlap=("overlap", "mean"),
                                                n_blind=("n_blind", "mean")).reset_index()
    g.to_csv(OUT / "dgp_c_overlap_scan_summary.csv", index=False)
    flips = {}
    for q, d in g.groupby("q"):
        p = d.pivot(index="shift", columns="beta", values="nominal")
        diff = p[0.5] - p[0.0]
        pos = diff[diff >= 0]
        flips[int(q)] = float(pos.index.min()) if len(pos) else None
    # Type-heterogeneous cost illustration at the primary q=85 setting.
    hrows = []
    for shift, d in df[(df.q == 85)].groupby("shift"):
        n_pos_total = 0.08 * cfg["n_per_seed"] * 0.3
        vals = {}
        for beta, db in d.groupby("beta"):
            n_nom = db.n_nominal_blind.mean()
            tp_total = db.overall_recall.mean() * n_pos_total
            tp_blind = db.nominal_blind_recall.mean() * n_nom
            tp_other = tp_total - tp_blind
            fn_blind = n_nom - tp_blind
            fn_other = (n_pos_total - n_nom) - tp_other
            fp = db.fpr.mean() * (0.92 * cfg["n_per_seed"] * 0.3)
            vals[beta] = {"cost": (5.0 * fn_other + 5.0 * 5 * fn_blind + fp) / cfg["n_per_seed"],
                          "fn_blind": fn_blind, "fn_other": fn_other, "fp": fp}
        d_other = vals[0.5]["fn_other"] - vals[0.0]["fn_other"]
        d_blind = vals[0.5]["fn_blind"] - vals[0.0]["fn_blind"]
        d_fp = vals[0.5]["fp"] - vals[0.0]["fp"]
        crit = -(5.0 * d_other + d_fp) / (5.0 * d_blind) if d_blind != 0 else np.inf
        hrows.append({"shift": shift, "cost_beta0": vals[0.0]["cost"],
                      "cost_beta0p5": vals[0.5]["cost"],
                      "benefit_beta0p5": vals[0.0]["cost"] - vals[0.5]["cost"],
                      "lambda_critical": crit})
    pd.DataFrame(hrows).to_csv(OUT / "dgp_c_heterogeneous_cost.csv", index=False)

    payload = {"flip_by_percentile": flips,
               "definition": cfg["flip_definition"],
               "config": cfg}
    (OUT / "dgp_c_overlap_scan.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
