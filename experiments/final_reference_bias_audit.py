#!/usr/bin/env python3
"""Final audit: corrected reference, zero-label handling, paired allocation and band propensity."""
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
    return (p * (1 - p) / n) / p**3 if p > 0 and n > 0 else np.nan


def width(pt, pb, nt, nb, corrected=False):
    if not (0 < pt < 1 and 0 < pb < 1):
        return np.nan
    lt = 1 / pt - 1
    lb = 1 / pb - 1
    if corrected:
        lt -= jensen(pt, nt)
        lb -= jensen(pb, nb)
    return lb - lt


def e2_setup():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app = tr.approved.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    m = fit_logistic(Xtr[app], ytr[app], CFG)
    score = np.asarray(predict_logistic(m, Xte))
    n = len(yte); order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15*n)]] = True
    band = np.zeros(n, bool); band[order[int(.29*n):int(.31*n)]] = True
    return Xte, te.approved.to_numpy(bool), yte, score, top, band


def main():
    # 1. Unified Jensen decomposition with corrected reference.
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")
    full_ref_raw = width(0.227687983, 0.110526316, 1423, 190, False)
    full_ref_corr = width(0.227687983, 0.110526316, 1423, 190, True)
    rows = []
    for est, d in u.groupby("estimator"):
        pt = d[d.quantity == "p_top"].iloc[0]
        pb = d[d.quantity == "p_B"].iloc[0]
        jt, jb = jensen(pt.estimate, pt.ESS), jensen(pb.estimate, pb.ESS)
        raw = width(pt.estimate, pb.estimate, pt.ESS, pb.ESS, False)
        corr = width(pt.estimate, pb.estimate, pt.ESS, pb.ESS, True)
        rows.append({"estimator": est, "raw_width": raw, "jensen_top": jt,
                     "jensen_B": jb, "jensen_total": jt + jb, "corrected_width": corr,
                     "raw_rel_error_ref_raw": (raw - full_ref_raw) / full_ref_raw,
                     "corrected_rel_error_ref_corrected": (corr - full_ref_corr) / full_ref_corr})
    dec = pd.DataFrame(rows)
    dec.to_csv(OUT / "final_jensen_decomposition.csv", index=False)

    # 2. E2 budget allocation with corrected reference, zero-label handling and paired diff.
    Xte, app_te, yte, score, top, band = e2_setup()
    n = len(yte)
    alloc_raw = []
    for budget in [500, 1000, 2000]:
        per = {}
        for strategy in ["proportional", "top_first", "boundary_first"]:
            vals = []
            for s in range(200):
                rng = np.random.default_rng(s + 1000)
                if strategy == "proportional":
                    lab = rng.random(n) < budget / n
                elif strategy == "top_first":
                    nt = min(int(.8*budget), top.sum())
                    lab = np.zeros(n, bool)
                    lab[rng.choice(np.where(top)[0], nt, replace=False)] = True
                    nb = min(budget - nt, band.sum())
                    if nb: lab[rng.choice(np.where(band)[0], nb, replace=False)] = True
                else:
                    nb = min(int(.8*budget), band.sum())
                    lab = np.zeros(n, bool)
                    lab[rng.choice(np.where(band)[0], nb, replace=False)] = True
                    nt = min(budget - nb, top.sum())
                    if nt: lab[rng.choice(np.where(top)[0], nt, replace=False)] = True
                nt_lab, nb_lab = int((top & lab).sum()), int((band & lab).sum())
                pt = yte[top & lab].mean() if nt_lab else np.nan
                pb = yte[band & lab].mean() if nb_lab else np.nan
                vals.append({"seed": s, "n_B": nb_lab, "pt": pt, "pb": pb,
                             "raw": width(pt, pb, nt_lab, nb_lab, False),
                             "corr": width(pt, pb, nt_lab, nb_lab, True)})
            per[strategy] = pd.DataFrame(vals)
        d = per["boundary_first"]["corr"] - per["top_first"]["corr"]
        d = d[np.isfinite(d)]
        for strategy, df in per.items():
            zero = int((df["pb"] == 0).sum())
            valid = df[df["pb"] > 0]
            rel = (valid["corr"] - full_ref_corr) / full_ref_corr
            rel = rel[np.isfinite(rel)]
            alloc_raw.append({"budget": budget, "strategy": strategy,
                              "zero_positive_replicates": zero, "status": "not estimable" if zero > 0 else "estimable",
                              "corrected_rel_error": float(rel.mean()) if len(rel) else np.nan,
                              "ci_lo": float(np.quantile(rel, .025)) if len(rel) else np.nan,
                              "ci_hi": float(np.quantile(rel, .975)) if len(rel) else np.nan,
                              "paired_diff_boundary_minus_top": float(d.mean()) if len(d) else np.nan,
                              "paired_diff_lo": float(np.quantile(d, .025)) if len(d) else np.nan,
                              "paired_diff_hi": float(np.quantile(d, .975)) if len(d) else np.nan})
    alloc = pd.DataFrame(alloc_raw)
    alloc.to_csv(OUT / "final_budget_allocation.csv", index=False)

    # 3. Boundary-band-specific propensity correction.
    band_score = score[band].reshape(-1, 1)
    y_band = yte[band]; lab_band = app_te[band]
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(band_score, lab_band).predict_proba(band_score)[:, 1], .01, .99)
    X_band = Xte[band]
    pi_full = np.clip(LogisticRegression(max_iter=1000, C=0.05).fit(X_band, lab_band).predict_proba(X_band)[:, 1], .01, .99)
    band_rows = []
    for name, e in [("band_score_pi", pi_score), ("band_full_pi", pi_full)]:
        w = 1 / e
        est = float(np.sum(w[lab_band] * y_band[lab_band]) / np.sum(w[lab_band]))
        band_rows.append({"estimator": name, "p_B_naive": float(y_band[lab_band].mean()),
                          "p_B_full": float(y_band.mean()), "p_B_corrected": est,
                          "ESS": float(np.sum(w[lab_band])**2 / np.sum(w[lab_band]**2)),
                          "pi_min": float(e.min()), "pi_max": float(e.max())})
    pd.DataFrame(band_rows).to_csv(OUT / "boundary_band_propensity.csv", index=False)

    # 4. n_B scan with zero-label fraction.
    pB = 0.110526316
    grid = np.arange(0, 401, 10)
    scans = []
    for nb in grid:
        draws = np.random.default_rng(42).binomial(max(nb,1), pB, 5000)
        zero_frac = float((draws == 0).mean())
        if nb == 0:
            scans.append({"n_B": nb, "zero_fraction": zero_frac, "median_error": np.nan, "p90_error": np.nan})
            continue
        draws = draws[draws > 0]
        err = (1/(draws/nb) - 1) / (1/pB - 1)
        scans.append({"n_B": nb, "zero_fraction": zero_frac,
                      "median_error": float(np.median(err)), "p90_error": float(np.quantile(err, .9))})
    scan = pd.DataFrame(scans)
    scan.to_csv(OUT / "final_nb_scan.csv", index=False)
    fig, ax = plt.subplots(2,1,figsize=(7,6),sharex=True,gridspec_kw={"height_ratios":[3,1]})
    ax[0].plot(scan.n_B[1:], scan.median_error[1:], label="median")
    ax[0].plot(scan.n_B[1:], scan.p90_error[1:], label="90th percentile")
    ax[0].axhline(.05, color="grey", ls="--", label="5%")
    ax[0].axhline(.10, color="grey", ls=":", label="10%")
    ax[0].set_ylabel("relative error of lambda_feas"); ax[0].legend(frameon=False, fontsize=8); ax[0].grid(alpha=.25)
    ax[1].plot(scan.n_B, scan.zero_fraction, color="#C00000")
    ax[1].set_ylabel("zero-label fraction"); ax[1].set_xlabel("boundary-band labeled cases n_B"); ax[1].grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig23_nb_scan.png", dpi=200)
    plt.close(fig)

    print(dec.round(3).to_string(index=False))
    print(alloc.round(3).to_string(index=False))
    print(pd.DataFrame(band_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
