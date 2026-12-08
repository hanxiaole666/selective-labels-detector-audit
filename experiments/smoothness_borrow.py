#!/usr/bin/env python3
"""B1/X1: how much does a smoothness assumption buy?

Proposition 7 is a Cramer-Rao bound for an estimator that sees only the n_B
in-band labels, so it is a design floor for that estimator class, not a bound on
every possible estimator. If p(s) is smooth, rows just outside the band carry
information about the band mean, and a local fit has smaller variance than the
binomial floor.

We measure three things per domain:
  * SE of the in-band-only mean (the binomial floor);
  * SE of a logistic fit on a window of ranks around the band, averaged over the
    band (bias-variance trade-off reported as a function of window width);
  * the efficiency multiplier m = (SE_floor / SE_smooth)^2 and the implied
    budget, which is n_prec/m.

Bias is measured against the full-label band mean, so a window that borrows too
widely is visibly penalised rather than silently preferred.
"""
from __future__ import annotations

import json
import sys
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
B = 400
SEED = 42
EPS = 0.10
WINDOWS = [0.002, 0.005, 0.01, 0.02, 0.04]


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def n_prec(p, eps=EPS):
    return 1 / (eps ** 2 * p * (1 - p)) if 0 < p < 1 else np.inf


def band_masks(score, band_lo=0.29, band_hi=0.31):
    n = len(score)
    order = np.argsort(-score)
    band = np.zeros(n, bool); band[order[int(band_lo * n):int(band_hi * n)]] = True
    return band, order


def smooth_estimate(score, y, band, lo_r, hi_r, boot_idx):
    """Logistic fit on the rank window, averaged over the band rows."""
    n = len(score)
    order = np.argsort(-score)
    win = np.zeros(n, bool)
    win[order[int(lo_r * n):int(hi_r * n)]] = True
    x = score.reshape(-1, 1)
    est, ses = [], []
    vals = []
    for idx in boot_idx:
        w, b = win[idx], band[idx]
        if w.sum() < 30 or b.sum() < 10 or len(np.unique(y[idx][w])) < 2:
            continue
        m = LogisticRegression(max_iter=2000).fit(x[idx][w], y[idx][w])
        pred = m.predict_proba(x[idx][b])[:, 1]
        vals.append(float(pred.mean()))
    est = float(np.mean(vals)) if vals else np.nan
    ses = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
    return est, ses, len(vals)


def run_domain(name, score, y, rng):
    band, order = band_masks(score)
    n_b = int(band.sum())
    p_b = float(y[band].mean())
    truth = endpoint(p_b)
    floor_se_p = float(np.sqrt(p_b * (1 - p_b) / n_b))
    floor_se_rel = float(np.sqrt(1 / (n_b * p_b * (1 - p_b))))
    n = len(y)
    boot_idx = [rng.integers(0, n, n) for _ in range(B)]
    rows = []
    for w in WINDOWS:
        lo_r, hi_r = 0.30 - w, 0.30 + w
        est, se, n_ok = smooth_estimate(score, y, band, lo_r, hi_r, boot_idx)
        # Relative SE must be taken on the lambda scale: SE(lambda) = SE(p)/p^2,
        # so SE(lambda)/lambda = SE(p)/[p(1-p)]. The binomial floor in the same
        # units is sqrt(1/(n p (1-p))).
        rel_se = se / (p_b * (1 - p_b)) if np.isfinite(se) else np.nan
        mult = (floor_se_rel / rel_se) ** 2 if rel_se and np.isfinite(rel_se) else np.nan
        rows.append({"domain": name, "window": 2 * w, "rank_lo": lo_r, "rank_hi": hi_r,
                     "n_band": n_b, "n_window": int(round((hi_r - lo_r) * n)),
                     "p_B_truth": p_b, "p_B_smooth": est,
                     "bias_pct": float((est - p_b) / p_b * 100) if np.isfinite(est) else np.nan,
                     "se_smooth": se, "rel_se_smooth_pct": rel_se * 100,
                     "rel_se_floor_pct": floor_se_rel * 100,
                     "efficiency_multiplier": mult,
                     "budget_design": int(np.ceil(n_prec(p_b))),
                     "budget_smooth": int(np.ceil(n_prec(p_b) / mult)) if np.isfinite(mult) and mult > 0 else -1,
                     "replications_ok": n_ok})
    return rows, {"domain": name, "n_band": n_b, "p_B": p_b,
                  "lambda_feas": truth, "rel_se_floor_pct": floor_se_rel * 100,
                  "floor_se_p": floor_se_p}


def main():
    rng = np.random.default_rng(SEED)
    rows, payload = [], []

    # E2
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_tr = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    r, info = run_domain("E2", score, yte, rng)
    rows += r; payload.append(info)

    # UCI
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m2 = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    r, info = run_domain("UCI", m2.predict_proba(Xte2)[:, 1], yte2, rng)
    rows += r; payload.append(info)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "smoothness_borrow.csv", index=False)
    (OUT / "smoothness_borrow.json").write_text(
        json.dumps({"B": B, "eps": EPS,
                    "note": "SE_smooth is the bootstrap standard deviation of a logistic fit on a "
                            "rank window around the band, averaged over band rows; SE_floor is the "
                            "binomial standard error of the in-band mean.",
                    "domains": payload, "rows": df.to_dict(orient="records")}, indent=2),
        encoding="utf-8")
    cols = ["domain", "window", "n_window", "p_B_truth", "p_B_smooth", "bias_pct",
            "rel_se_smooth_pct", "rel_se_floor_pct", "efficiency_multiplier",
            "budget_design", "budget_smooth"]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
