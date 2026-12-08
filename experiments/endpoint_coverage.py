#!/usr/bin/env python3
"""X1: endpoint CI coverage and certified-window validity under selective labels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
B = 500
RNG = np.random.default_rng(42)


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def snips(y, lab, w, mask):
    take = mask & lab
    if not take.any():
        return np.nan
    return float(np.sum(y[take] * w[take]) / np.sum(w[take]))


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    obs_te = te.observable.to_numpy(bool)
    n = len(yte)

    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15*n)]] = True
    band = np.zeros(n, bool); band[order[int(.29*n):int(.31*n)]] = True

    s_tr = score.reshape(-1, 1)
    # score is test-only; fit score propensity using training score
    s_tr_model = np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1)
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(s_tr_model, app_tr).predict_proba(s_tr)[:, 1], .01, .99)
    pi_full = np.zeros(n)
    for it, iv in KFold(5, shuffle=True, random_state=42).split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app_tr[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    lo, hi = np.quantile(pi_full, [.05, .95])
    pi_full = np.clip(pi_full, lo, hi)

    truth_t, truth_b = endpoint(yte[top].mean()), endpoint(yte[band].mean())
    estimates = {name: {"t": [], "b": []} for name in
                 ["full_label", "approved_mask", "observable_mask", "ips_score", "ips_full_clip5"]}
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        ys, apps, obss = yte[idx], app_te[idx], obs_te[idx]
        ts, bs = top[idx], band[idx]
        ws, wf = 1/pi_score[idx], 1/pi_full[idx]
        vals = {
            "full_label": (ys[ts].mean(), ys[bs].mean()),
            "approved_mask": (ys[ts & apps].mean() if (ts & apps).any() else np.nan,
                              ys[bs & apps].mean() if (bs & apps).any() else np.nan),
            "observable_mask": (ys[ts & obss].mean() if (ts & obss).any() else np.nan,
                                ys[bs & obss].mean() if (bs & obss).any() else np.nan),
            "ips_score": (snips(ys, apps, ws, ts), snips(ys, apps, ws, bs)),
            "ips_full_clip5": (snips(ys, apps, wf, ts), snips(ys, apps, wf, bs)),
        }
        for name, (pt, pb) in vals.items():
            estimates[name]["t"].append(endpoint(pt))
            estimates[name]["b"].append(endpoint(pb))

    rows = []
    for name, d in estimates.items():
        t = np.asarray(d["t"], float); b = np.asarray(d["b"], float)
        t = t[np.isfinite(t)]; b = b[np.isfinite(b)]
        tlo, thi = np.quantile(t, [.025, .975])
        blo, bhi = np.quantile(b, [.025, .975])
        cov_t = float(np.mean((tlo <= truth_t) & (truth_t <= thi)))
        cov_b = float(np.mean((blo <= truth_b) & (truth_b <= bhi)))
        cert_lo, cert_hi = thi, blo
        nonempty = float(np.mean(cert_lo < cert_hi))
        subset_valid = float(np.mean((cert_lo >= truth_t) & (cert_hi <= truth_b) & (cert_lo < cert_hi)))
        # Joint bootstrap calibration of the two endpoint errors.
        t2 = np.asarray(d["t"], float); b2 = np.asarray(d["b"], float)
        pair = np.isfinite(t2) & np.isfinite(b2)
        e_star = t2[pair] - truth_t
        e_feas = b2[pair] - truth_b
        chosen_a = None
        for a in np.linspace(.05, .001, 200):
            qs = float(np.quantile(e_star, 1 - a))
            qf = float(np.quantile(e_feas, a))
            jc = float(np.mean((e_star <= qs) & (e_feas >= qf)))
            if jc >= .95:
                chosen_a, q_star, q_feas, joint_cover = a, qs, qf, jc
                break
        if chosen_a is None:
            chosen_a, q_star, q_feas = .001, float(np.quantile(e_star,.999)), float(np.quantile(e_feas,.001))
            joint_cover = float(np.mean((e_star <= q_star) & (e_feas >= q_feas)))
        cal_cert_lo = float(np.median(t2[pair]) - q_star)
        cal_cert_hi = float(np.median(b2[pair]) - q_feas)
        cal_subset_valid = float((cal_cert_lo >= truth_t) and (cal_cert_hi <= truth_b) and (cal_cert_lo < cal_cert_hi))
        rows.append({"estimator": name, "lambda_star_median": float(np.median(t)),
                     "lambda_star_lo": tlo, "lambda_star_hi": thi,
                     "lambda_feas_median": float(np.median(b)),
                     "lambda_feas_lo": blo, "lambda_feas_hi": bhi,
                     "cover_lambda_star": cov_t, "cover_lambda_feas": cov_b,
                     "certificate_nonempty": nonempty, "certificate_subset_valid": subset_valid,
                     "joint_alpha": float(chosen_a), "joint_q_star": q_star, "joint_q_feas": q_feas,
                     "joint_calibrated_coverage": joint_cover,
                     "calibrated_certificate_lo": cal_cert_lo,
                     "calibrated_certificate_hi": cal_cert_hi,
                     "calibrated_subset_valid": cal_subset_valid})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "endpoint_coverage.csv", index=False)
    payload = {"truth_lambda_star": truth_t, "truth_lambda_feas": truth_b,
               "B": B, "rows": df.to_dict(orient="records")}
    (OUT / "endpoint_coverage.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
