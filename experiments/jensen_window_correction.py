#!/usr/bin/env python3
"""B1/X1/X2/X3: Jensen correction, error decomposition and n_B threshold scan."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def jensen(p, n):
    var = p * (1 - p) / n
    return var / p**3 if p > 0 else np.nan


def window_from(p_top, p_b, n_top, n_b, correct=False):
    if not (0 < p_top < 1 and 0 < p_b < 1):
        return np.nan
    lt = 1 / p_top - 1
    lb = 1 / p_b - 1
    if correct:
        lt -= jensen(p_top, n_top)
        lb -= jensen(p_b, n_b)
    return lb - lt


def main():
    # Unified-mask error decomposition.
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")
    rows = []
    for est, d in u.groupby("estimator"):
        pt = d[d.quantity == "p_top"].iloc[0]
        pb = d[d.quantity == "p_B"].iloc[0]
        jt, jb = jensen(pt.estimate, pt.ESS), jensen(pb.estimate, pb.ESS)
        raw = window_from(pt.estimate, pb.estimate, pt.ESS, pb.ESS, False)
        corr = window_from(pt.estimate, pb.estimate, pt.ESS, pb.ESS, True)
        full = window_from(0.227687983, 0.110526316, 1423, 190, False)
        rows.append({"estimator": est, "raw_width": raw, "jensen_top": jt, "jensen_B": jb,
                     "jensen_total": jt + jb, "corrected_width": corr,
                     "residual_mask_bias": raw - corr - (jt + jb),
                     "raw_rel_error": (raw - full) / full,
                     "corrected_rel_error": (corr - full) / full})
    dec = pd.DataFrame(rows)
    dec.to_csv(OUT / "jensen_error_decomposition.csv", index=False)

    # Recompute E2 allocation with per-seed values and a Jensen-corrected variant.
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool); ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    m = fit_logistic(Xtr[app], ytr[app], CFG)
    score = np.asarray(predict_logistic(m, Xte))
    n = len(yte); order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15*n)]] = True
    band = np.zeros(n, bool); band[order[int(.29*n):int(.31*n)]] = True
    full_width = window_from(yte[top].mean(), yte[band].mean(), top.sum(), band.sum(), False)
    alloc_rows = []
    for budget in [500, 1000, 2000]:
        for strategy in ["proportional", "top_first", "boundary_first"]:
            raw_w, corr_w, raw_re, corr_re = [], [], [], []
            n_band_labels = []
            for s in range(200):
                rng = np.random.default_rng(s + 1000)
                if strategy == "proportional":
                    lab = rng.random(n) < budget / n
                elif strategy == "top_first":
                    nt = min(int(.8*budget), top.sum())
                    lab = np.zeros(n, bool); lab[rng.choice(np.where(top)[0], nt, replace=False)] = True
                    nb = min(budget-nt, band.sum())
                    if nb: lab[rng.choice(np.where(band)[0], nb, replace=False)] = True
                else:
                    nb = min(int(.8*budget), band.sum())
                    lab = np.zeros(n, bool); lab[rng.choice(np.where(band)[0], nb, replace=False)] = True
                    nt = min(budget-nb, top.sum())
                    if nt: lab[rng.choice(np.where(top)[0], nt, replace=False)] = True
                nt_lab, nb_lab = int((top & lab).sum()), int((band & lab).sum())
                n_band_labels.append(nb_lab)
                pt = yte[top & lab].mean() if nt_lab else np.nan
                pb = yte[band & lab].mean() if nb_lab else np.nan
                raw = window_from(pt, pb, nt_lab, nb_lab, False)
                corr = window_from(pt, pb, nt_lab, nb_lab, True)
                raw_w.append(raw); corr_w.append(corr)
                raw_re.append((raw-full_width)/full_width if np.isfinite(raw) else np.nan)
                corr_re.append((corr-full_width)/full_width if np.isfinite(corr) else np.nan)
            a = np.asarray(raw_re, float); b = np.asarray(corr_re, float)
            a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
            alloc_rows.append({"budget": budget, "strategy": strategy,
                               "mean_n_B": float(np.mean(n_band_labels)),
                               "raw_rel_error": float(a.mean()) if len(a) else np.nan,
                               "raw_ci_lo": float(np.quantile(a,.025)) if len(a) else np.nan,
                               "raw_ci_hi": float(np.quantile(a,.975)) if len(a) else np.nan,
                               "corrected_rel_error": float(b.mean()) if len(b) else np.nan,
                               "corrected_ci_lo": float(np.quantile(b,.025)) if len(b) else np.nan,
                               "corrected_ci_hi": float(np.quantile(b,.975)) if len(b) else np.nan,
                               "n_invalid_raw": int(len(raw_w)-len(a))})
    alloc = pd.DataFrame(alloc_rows)
    alloc.to_csv(OUT / "jensen_budget_allocation.csv", index=False)

    # n_B scan for p_B = full-label value.
    pB = 0.110526316
    grid = np.arange(10, 401, 10)
    scan = []
    for nb in grid:
        draws = np.random.default_rng(42).binomial(nb, pB, 5000) / nb
        draws = draws[draws > 0]
        lam = 1/draws - 1
        err = (lam - (1/pB - 1)) / (1/pB - 1)
        scan.append({"n_B": nb, "median_error": float(np.median(err)),
                     "p90_error": float(np.quantile(err,.9)),
                     "mean_error": float(np.mean(err))})
    scan_df = pd.DataFrame(scan); scan_df.to_csv(OUT / "n_b_scan.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5,4.2))
    ax.plot(scan_df.n_B, scan_df.median_error, label="median")
    ax.plot(scan_df.n_B, scan_df.p90_error, label="90th percentile")
    ax.axhline(.05, color="grey", ls="--", label="5%")
    ax.axhline(.10, color="grey", ls=":", label="10%")
    ax.set_xlabel("boundary-band labeled cases n_B"); ax.set_ylabel("relative error of lambda_feas")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig23_nb_scan.png", dpi=200)
    plt.close(fig)

    payload = {"full_width": full_width, "jensen_decomposition": dec.to_dict(orient="records"),
               "note": "Jensen correction subtracts Var(p_hat)/p_hat^3 from 1/p_hat."}
    (OUT / "jensen_window_correction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(dec.round(3).to_string(index=False))
    print(alloc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
