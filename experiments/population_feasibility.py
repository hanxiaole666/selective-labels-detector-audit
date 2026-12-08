#!/usr/bin/env python3
"""B1/X1: the population constraint.

The band has a finite population N_B = w * N_test. When the band is fully
labelled, n_B = N_B and no further boundary labels exist to buy. A required
n_B above N_B is not expensive, it is infeasible: it needs more rows in the
test population, or a wider band estimating a different quantity.

For every domain and target precision this script reports the required n_B,
the test population that would be needed at the declared band width, and a
three-way status: met, underfunded (n_B < required <= N_B, buyable), or
infeasible (required > N_B, not buyable).
"""
from __future__ import annotations

import json
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
SEED = 42
WIDTH = 0.02
LEVELS = [0.20, 0.10, 0.05]


def band_of(score):
    n = len(score)
    order = np.argsort(-score)
    b = np.zeros(n, bool)
    b[order[int((0.30 - WIDTH / 2) * n):int((0.30 + WIDTH / 2) * n)]] = True
    return b


def main():
    specs = []
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app], tr.y_true.to_numpy(int)[app], CFG)
    specs.append(("E2", np.asarray(predict_logistic(sm, Xte)), te.y_true.to_numpy(int),
                  te.approved.to_numpy(bool)))

    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xt, ytr2, yt = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    specs.append(("UCI", m.predict_proba(Xt)[:, 1], yt, np.ones(len(yt), bool)))

    try:
        from sklearn.datasets import fetch_openml
        cg = fetch_openml(name="credit-g", version=1, as_frame=True).frame
        ycg = (cg["class"].astype(str) == "bad").to_numpy(int)
        Xcg = pd.get_dummies(cg.drop(columns=["class"]), dummy_na=True, dtype=float)
        Xtr3, Xte3, ytr3, yte3 = train_test_split(Xcg, ycg, test_size=.4,
                                                  random_state=SEED, stratify=ycg)
        m3 = LogisticRegression(max_iter=3000).fit(Xtr3, ytr3)
        specs.append(("credit-g", m3.predict_proba(Xte3)[:, 1], yte3, np.ones(len(yte3), bool)))
    except Exception as e:  # pragma: no cover
        print("credit-g unavailable:", e)

    rows = []
    for name, score, y, mask in specs:
        n_test = len(y)
        band = band_of(score)
        n_b_pop = int(band.sum())
        n_b_lab = int((band & mask).sum())
        p_b = float(y[band].mean())
        for eps in LEVELS:
            req = int(ceil(1 / (eps ** 2 * p_b * (1 - p_b))))
            if n_b_lab >= req:
                status = "met"
            elif req <= n_b_pop:
                status = "underfunded"
            else:
                status = "infeasible"
            rows.append({"domain": name, "test_rows": n_test, "band_width": WIDTH,
                         "N_B": n_b_pop, "n_B_labelled": n_b_lab, "p_B": p_b,
                         "eps": eps, "n_B_required": req, "status": status,
                         "test_rows_needed": int(ceil(req / WIDTH)),
                         "shortfall_vs_labelled": req / n_b_lab})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "population_feasibility.csv", index=False)

    # width at which the requirement becomes feasible: n_req(w) <= w * N_test
    star_rows = []
    for name, score, y, mask in specs:
        n_test = len(y)
        order = np.argsort(-score)
        for eps in LEVELS:
            found = None
            for w in np.arange(0.02, 0.95, 0.005):
                lo_i = max(0, int((0.30 - w / 2) * n_test))
                hi_i = min(n_test, int((0.30 + w / 2) * n_test))
                if hi_i - lo_i < 5:
                    continue
                b = np.zeros(n_test, bool); b[order[lo_i:hi_i]] = True
                if b.sum() == 0:
                    continue
                p_b = float(y[b].mean())
                if not (0 < p_b < 1):
                    continue
                req = int(ceil(1 / (eps ** 2 * p_b * (1 - p_b))))
                if req <= int(b.sum()):
                    found = {"domain": name, "eps": eps, "w_star": float(w),
                             "N_B_at_w_star": int(b.sum()), "n_req_at_w_star": req,
                             "p_B_at_w_star": p_b,
                             "lambda_feas_at_w_star": (1 / p_b - 1) if 0 < p_b < 1 else float("nan"),
                             "test_rows": n_test}
                    break
            star_rows.append(found or {"domain": name, "eps": eps, "w_star": float("nan"),
                                       "N_B_at_w_star": -1, "n_req_at_w_star": -1,
                                       "p_B_at_w_star": float("nan"),
                                       "lambda_feas_at_w_star": float("nan"), "test_rows": n_test})
    star = pd.DataFrame(star_rows)
    base = pd.read_csv(OUT / "bandwidth_sweep.csv")
    base = base[base.width == 0.02][["domain", "lambda_feas", "p_B"]].rename(
        columns={"lambda_feas": "lambda_feas_at_2pct", "p_B": "p_B_at_2pct"})
    star = star.merge(base, on="domain", how="left")
    star["estimand_shift_pct"] = (star.lambda_feas_at_w_star / star.lambda_feas_at_2pct - 1) * 100
    star.to_csv(OUT / "width_star.csv", index=False)
    (OUT / "population_feasibility.json").write_text(json.dumps({
        "rule": "met if n_B>=required; underfunded if n_B<required<=N_B; "
                "infeasible if required>N_B",
        "band_width": WIDTH, "rows": df.to_dict(orient="records"),
        "width_star": star.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(df[["domain", "test_rows", "N_B", "n_B_labelled", "eps", "n_B_required",
              "status", "test_rows_needed"]].round(4).to_string(index=False))
    print()
    print(star[["domain", "eps", "w_star", "N_B_at_w_star", "n_req_at_w_star",
                "lambda_feas_at_w_star", "estimand_shift_pct"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
