#!/usr/bin/env python3
"""B2/X3: error rates of the identification diagnostic.

The diagnostic flags a configuration when the full-feature inverse-propensity
weights have ESS < 100 or when the full-feature and score-only corrected band
rates disagree by more than 50%. Neither threshold has been calibrated, and the
second has never fired. This script supplies the confusion matrix against known
bias, and sweeps both thresholds.

Configurations with a known sign of the bias:
  * E2 real masks, bias measured against the full-label band rate;
  * the calibrated E2 acquisition simulation;
  * the UCI within-band family, where bias is the mean over 400 label draws;
  * the UCI availability-rate family, where the mask is score-only by
    construction and the bias should be zero.

A configuration counts as truly biased when |bias of p_B| exceeds 10%, the
tolerance used for c* in the within-band sweep.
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
SEED = 42
BIAS_LIMIT = 0.10
ESS_GRID = [50, 100, 150, 200]
SHIFT_GRID = [0.2, 0.5, 1.0]


def ess(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if w.size and np.sum(w ** 2) > 0 else 0.0


def hajek(y, w):
    return float(np.sum(y * w) / np.sum(w)) if np.sum(w) > 0 else np.nan


def diagnostic(y, lab, band, pi_score, pi_full):
    take = band & lab
    if not take.any():
        return np.nan, np.nan
    wf = 1 / np.clip(pi_full[take], 1e-6, 1)
    ws = 1 / np.clip(pi_score[take], 1e-6, 1)
    ff, sc = hajek(y[take], wf), hajek(y[take], ws)
    shift = abs(ff - sc) / sc if sc and np.isfinite(sc) else np.nan
    return ess(wf), shift


def e2_rows():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    y = te.y_true.to_numpy(int); ytr = tr.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    n = len(y); order = np.argsort(-score)
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    p_truth = float(y[band].mean())

    s_tr = np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1)
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(s_tr, app_tr)
                       .predict_proba(score.reshape(-1, 1))[:, 1], .01, .99)
    from sklearn.model_selection import KFold
    pi_full = np.zeros(n)
    for it, _ in KFold(5, shuffle=True, random_state=42).split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app_tr[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    lo, hi = np.quantile(pi_full, [.05, .95])
    pi_full = np.clip(pi_full, lo, hi)

    rows = []
    for name, mask in [("E2 approved mask", app_te),
                       ("E2 observable flag", te.observable.to_numpy(bool)),
                       ("E2 score IPS", app_te),
                       ("E2 full-feature IPS", app_te)]:
        p_obs = float(y[band & mask].mean())
        e, sh = diagnostic(y, mask, band, pi_score, pi_full)
        rows.append({"config": name, "domain": "E2",
                     "bias_pct": (p_obs - p_truth) / p_truth * 100,
                     "ess_ff": e, "shift_ff_vs_score": sh})
    return rows, p_truth


def uci_rows():
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    score = m.predict_proba(Xte)[:, 1]
    n = len(yte); order = np.argsort(-score)
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    p_truth = float(yte[band].mean())
    s_std = (score - score.mean()) / (score.std() + 1e-12)
    u = np.random.default_rng(SEED).random(n)
    base = np.exp(-2.5 * score)

    # Biases for the delta family come from the 400-draw sweep.
    wb = pd.read_csv(OUT / "within_band_variation.csv")
    rows = []
    # delta family: regenerate each mask with the same construction
    y_res = yte - np.polyval(np.polyfit(score[band], yte[band], 1), score)
    y_res = (y_res - y_res.mean()) / (y_res.std() + 1e-12)
    noise = np.random.default_rng(SEED).normal(size=n)
    for _, r in wb.iterrows():
        delta, gamma = float(r.delta_within), float(r.gamma_score)
        z = y_res
        A = np.vstack([np.ones(band.sum()), score[band]]).T
        coef, *_ = np.linalg.lstsq(A, z[band], rcond=None)
        z_res = z - (coef[0] + coef[1] * score)
        z_res = (z_res - z_res.mean()) / (z_res.std() + 1e-12)
        eta = gamma * s_std + delta * z_res
        lo_, hi_ = -20.0, 20.0
        for _ in range(80):
            mid = (lo_ + hi_) / 2
            if np.mean(1 / (1 + np.exp(-(eta + mid)))) < 0.70:
                lo_ = mid
            else:
                hi_ = mid
        p = 1 / (1 + np.exp(-(eta + (lo_ + hi_) / 2)))
        lab = u < p
        pi_ff = np.clip(LogisticRegression(max_iter=3000).fit(Xte, lab.astype(int))
                        .predict_proba(Xte)[:, 1], .01, .99)
        pi_sc = np.clip(LogisticRegression(max_iter=3000).fit(s_std.reshape(-1, 1), lab.astype(int))
                        .predict_proba(s_std.reshape(-1, 1))[:, 1], .01, .99)
        e, sh = diagnostic(yte, lab, band, pi_sc, pi_ff)
        rows.append({"config": f"UCI {r.arm}", "domain": "UCI",
                     "bias_pct": float(r.p_B_rel_bias_pct), "ess_ff": e, "shift_ff_vs_score": sh})

    # rate family: score-only masking, bias should be near zero
    for source in ["outcome", "approval"]:
        for rate in [0.94, 0.70, 0.50]:
            p_mask = (np.full(n, rate) if source == "outcome"
                      else np.clip(rate * base / base.mean(), 0, 1))
            lab = u < p_mask
            rng_rep = np.random.default_rng(SEED + 7)
            rep = [float(yte[band & (rng_rep.random(n) < p_mask)].mean()) for _ in range(300)]
            bias = (np.mean(rep) - p_truth) / p_truth * 100
            pi_ff = np.clip(LogisticRegression(max_iter=3000).fit(Xte, lab.astype(int))
                            .predict_proba(Xte)[:, 1], .01, .99)
            pi_sc = np.clip(LogisticRegression(max_iter=3000).fit(s_std.reshape(-1, 1), lab.astype(int))
                            .predict_proba(s_std.reshape(-1, 1))[:, 1], .01, .99)
            e, sh = diagnostic(yte, lab, band, pi_sc, pi_ff)
            rows.append({"config": f"UCI {source}@{rate:.2f}", "domain": "UCI",
                         "bias_pct": bias, "ess_ff": e, "shift_ff_vs_score": sh})
    return rows, p_truth


def confusion(df, ess_min, shift_max):
    flag = (df.ess_ff < ess_min) | (df.shift_ff_vs_score > shift_max)
    true_bad = df.bias_pct.abs() > BIAS_LIMIT * 100
    tp = int((flag & true_bad).sum()); fp = int((flag & ~true_bad).sum())
    fn = int((~flag & true_bad).sum()); tn = int((~flag & ~true_bad).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"ess_min": ess_min, "shift_max": shift_max,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": sens, "specificity": spec}


def main():
    rows_a, pt_a = e2_rows()
    rows_b, pt_b = uci_rows()
    df = pd.DataFrame(rows_a + rows_b)
    df["true_biased"] = df.bias_pct.abs() > BIAS_LIMIT * 100
    df["flag_ess"] = df.ess_ff < 100
    df["flag_shift"] = df.shift_ff_vs_score > 0.50
    df.to_csv(OUT / "diagnostic_confusion.csv", index=False)

    main_cm = confusion(df, 100, 0.50)
    sweep = [confusion(df, e, s) for e in ESS_GRID for s in SHIFT_GRID]
    pd.DataFrame(sweep).to_csv(OUT / "diagnostic_threshold_sweep.csv", index=False)

    # Which rule fired on each true-positive, and what the shift-only rule would do.
    detail = df[["config", "bias_pct", "ess_ff", "shift_ff_vs_score", "true_biased",
                 "flag_ess", "flag_shift"]].copy()
    detail.to_csv(OUT / "diagnostic_detail.csv", index=False)

    (OUT / "diagnostic_confusion.json").write_text(json.dumps({
        "bias_limit_pct": BIAS_LIMIT * 100,
        "rule": "flag if ESS_ff < ess_min OR shift > shift_max",
        "confusion": main_cm, "threshold_sweep": sweep,
        "p_B_E2": pt_a, "p_B_UCI": pt_b,
        "n_configs": len(df),
        "shift_rule_alone_tp": int(((df.shift_ff_vs_score > .5) & df.true_biased).sum()),
        "shift_rule_alone_fp": int(((df.shift_ff_vs_score > .5) & ~df.true_biased).sum()),
    }, indent=2), encoding="utf-8")
    print(detail.round(3).to_string(index=False))
    print("\nmain confusion (ESS<100 or shift>50%):", main_cm)
    print("\nsweep:")
    print(pd.DataFrame(sweep).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
