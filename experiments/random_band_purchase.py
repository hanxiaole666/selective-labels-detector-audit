#!/usr/bin/env python3
"""X1: buy boundary labels at random inside the band.

Two schemes at the same marginal label rate:
  status_quo   labels arrive with the approval decision (outcome-dependent)
  random       a uniformly random subset of the band is labelled, ignoring outcome

Part A runs on the real E2 boundary band (190 rows, 86 approved). Part B runs a
calibrated simulation at the Proposition 7 budget (n_B = 1,018 labels) so that
the precision gate can actually be met. The calibration matches E2: band rate
p_B = 0.1105, marginal availability 0.4526, and observed approved-band rate
0.0349, which gives P(approved | y=1) = 0.143 and P(approved | y=0) = 0.491.

Prediction, and the point of the design theorem: within-band random acquisition
makes the label propensity constant inside the band, so the layer bias and the
contrast compression are identically zero and the Proposition 7 budget is not
only necessary but sufficient. The same budget then yields a valid certificate,
while outcome-dependent acquisition yields a confidently wrong one.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
R = 500
R_SIM = 3000
EPS = 0.10
SEED = 42


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def n_prec(p, eps=EPS):
    return 1 / (eps ** 2 * p * (1 - p)) if 0 < p < 1 else np.inf


def ci_lambda(p_hat, n_lab, z=1.96):
    """Wilson interval on p, mapped monotonically to lambda = 1/p - 1.

    The delta-method interval undercovers here because lambda is strongly convex
    at small p; the Wilson interval is the standard small-sample remedy and the
    map p -> 1/p - 1 is monotone, so the endpoints simply swap.
    """
    if not (0 < p_hat < 1) or n_lab < 2:
        return np.nan, np.nan
    k = p_hat * n_lab
    d = 1 + z * z / n_lab
    c = (p_hat + z * z / (2 * n_lab)) / d
    h = z * np.sqrt(p_hat * (1 - p_hat) / n_lab + z * z / (4 * n_lab * n_lab)) / d
    lo_p, hi_p = max(c - h, 1e-9), min(c + h, 1 - 1e-9)
    return 1 / hi_p - 1, 1 / lo_p - 1


def part_a():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    yte = te.y_true.to_numpy(int)
    ytr = tr.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    n = len(yte)

    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True

    truth_t = endpoint(yte[top].mean())
    truth_b = endpoint(yte[band].mean())
    band_idx = np.flatnonzero(band)
    n_band = len(band_idx)
    n_appr = int(app_te[band_idx].sum())
    rate = n_appr / n_band
    rng = np.random.default_rng(SEED)

    rows = []
    for scheme in ["full", "status_quo", "random"]:
        est_b, est_t, cov_b, cov_t, n_labs = [], [], [], [], []
        for _ in range(R):
            if scheme == "full":
                take = band_idx
            elif scheme == "status_quo":
                take = band_idx[app_te[band_idx]]
            else:
                take = rng.choice(band_idx, size=n_appr, replace=False)
            p_b = yte[take].mean()
            p_t = yte[top].mean()  # top endpoint held at full labels to isolate the band
            lo, hi = ci_lambda(p_b, len(take))
            est_b.append(endpoint(p_b)); est_t.append(endpoint(p_t))
            cov_b.append(float(lo <= truth_b <= hi))
            cov_t.append(float(True))  # top uses full labels, so this is exact
            n_labs.append(len(take))
        pb_mean = float(np.mean([1 / (e + 1) for e in est_b]))
        rows.append({"domain": "E2", "scheme": scheme, "n_labels": int(np.mean(n_labs)),
                     "marginal_rate": rate, "p_B_hat": pb_mean,
                     "p_B_true_full_label": float(yte[band].mean()),
                     "p_B_rel_bias_pct": float((pb_mean - yte[band].mean()) / yte[band].mean() * 100),
                     "lambda_feas_hat": float(np.mean(est_b)),
                     "lambda_feas_rel_bias_pct": float(
                         (np.mean(est_b) - truth_b) / truth_b * 100),
                     "attainable_eps": float(1 / np.sqrt(np.mean(n_labs) * pb_mean * (1 - pb_mean))),
                     "coverage_lambda_star": float(np.mean(cov_t)),
                     "coverage_lambda_feas": float(np.mean(cov_b))})
    return rows, {"truth_lambda_star": truth_t, "truth_lambda_feas": truth_b,
                  "p_B_full_label": float(yte[band].mean()), "n_band": n_band,
                  "n_approved_in_band": n_appr, "marginal_rate": rate}


def part_b():
    """Calibrated simulation at the Proposition 7 budget."""
    # Calibrated to the current audit: p_B = 22/190, 4 of 88 approved band rows.
    p_b_true = 0.1157894736842105
    rate = 0.4526
    p_obs_approved = 4 / 88
    a1 = p_obs_approved * rate / p_b_true
    a0 = (rate - p_b_true * a1) / (1 - p_b_true)
    # The gate sits exactly at n_prec, so a practitioner buys a small buffer.
    buffer = 1.05
    n_lab_target = int(np.ceil(n_prec(p_b_true, EPS) * buffer))
    n_band = int(round(n_lab_target / rate))
    truth_b = endpoint(p_b_true)
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for scheme in ["status_quo", "random"]:
        est, cov_list, n_lab, e_hat = [], [], [], []
        for _ in range(R_SIM):
            y = (rng.random(n_band) < p_b_true).astype(int)
            if scheme == "status_quo":
                pi = np.where(y == 1, a1, a0)
            else:
                pi = np.full(n_band, rate)
            lab = rng.random(n_band) < pi
            if lab.sum() < 2:
                continue
            p_hat = y[lab].mean()
            lo, hi = ci_lambda(p_hat, int(lab.sum()))
            est.append(endpoint(p_hat))
            cov_list.append(float(lo <= truth_b <= hi))
            n_lab.append(int(lab.sum()))
            e_hat.append(1 / np.sqrt(lab.sum() * p_hat * (1 - p_hat)))
        pb_mean = float(np.mean([1 / (e + 1) for e in est]))
        eps_med = float(np.median(e_hat))
        n_med = int(np.median(n_lab))
        cov = float(np.mean(cov_list))
        mc_se = float(np.sqrt(cov * (1 - cov) / len(cov_list)))
        # The gate allows for Monte Carlo error: coverage + 2 MC s.e. must reach 0.95.
        state = ("certified-conditional"
                 if (cov + 2 * mc_se >= .95 and n_med >= n_prec(pb_mean, EPS))
                 else "uncertifiable")
        rows.append({"domain": "E2-sim", "scheme": scheme, "n_labels": n_med,
                     "marginal_rate": rate, "p_B_hat": pb_mean,
                     "p_B_true_full_label": p_b_true,
                     "p_B_rel_bias_pct": float((pb_mean - p_b_true) / p_b_true * 100),
                     "lambda_feas_rel_bias_pct": float((np.mean(est) - truth_b) / truth_b * 100),
                     "attainable_eps": eps_med, "coverage_lambda_feas": cov,
                     "coverage_mc_se": mc_se, "n_prec_at_estimate": n_prec(pb_mean, EPS),
                     "state": state})
    calib = {"p_B_true": p_b_true, "marginal_rate": rate,
             "p_obs_approved_band": p_obs_approved,
             "pi_given_y1": float(a1), "pi_given_y0": float(a0),
             "budget_buffer": buffer, "n_labels_target": n_lab_target,
             "n_band_rows": n_band, "replications": R_SIM}
    return rows, calib


def main():
    rows_a, info = part_a()
    rows_b, calib = part_b()
    df = pd.DataFrame(rows_a + rows_b)
    df.to_csv(OUT / "random_band_purchase.csv", index=False)
    (OUT / "random_band_purchase.json").write_text(
        json.dumps({"part_a": info, "part_b_calibration": calib,
                    "rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    cols = ["domain", "scheme", "n_labels", "marginal_rate", "p_B_hat", "p_B_rel_bias_pct",
            "attainable_eps", "coverage_lambda_feas"]
    print(df[cols].round(4).to_string(index=False))
    if "state" in df:
        print("\nstates:", df.state.dropna().to_dict())


if __name__ == "__main__":
    main()
