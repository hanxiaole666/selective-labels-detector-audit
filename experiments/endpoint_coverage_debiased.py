#!/usr/bin/env python3
"""B1/X3: endpoint coverage AFTER bias correction, replacing the uninformative
joint-bootstrap nominal-level column.

Corrections applied to every bootstrap replicate:
  * Jensen / Prop 5: lambda_BC = 1/p_hat - v_hat/p_hat^3 - 1, v_hat = p_hat(1-p_hat)/n.
  * Source correction / Prop 4: for selected-label estimators (approved mask,
    IPS variants) p is re-estimated by a Hajek IPW ratio on the labelled subset
    using the cross-fitted full-feature label propensity, clipped at 5/95.
    Full-label and observable-mask rows use the Jensen correction only, because
    their label source is the outcome field rather than an approval decision.
"""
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
NAMES = ["full_label", "approved_mask", "observable_mask", "ips_score", "ips_full_clip5"]


def endpoint(p: float) -> float:
    return 1 / p - 1 if 0 < p < 1 else np.nan


def jensen_endpoint(p: float, n: int) -> float:
    if not np.isfinite(p) or p <= 0 or p >= 1 or n < 2:
        return np.nan
    v = p * (1 - p) / n
    return float(1 / p - v / p ** 3 - 1)


def snips(y, lab, w, mask):
    take = mask & lab
    if not take.any() or np.sum(w[take]) <= 0:
        return np.nan
    return float(np.sum(y[take] * w[take]) / np.sum(w[take]))


def main() -> None:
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
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True

    s_tr_model = np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1)
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(s_tr_model, app_tr)
                       .predict_proba(score.reshape(-1, 1))[:, 1], .01, .99)
    pi_full = np.zeros(n)
    for it, iv in KFold(5, shuffle=True, random_state=42).split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app_tr[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    lo, hi = np.quantile(pi_full, [.05, .95])
    pi_full = np.clip(pi_full, lo, hi)

    truth_t = endpoint(yte[top].mean())
    truth_b = endpoint(yte[band].mean())
    raw = {k: {"t": [], "b": []} for k in NAMES}
    bc = {k: {"t": [], "b": []} for k in NAMES}

    for _ in range(B):
        idx = RNG.integers(0, n, n)
        ys, apps, obss = yte[idx], app_te[idx], obs_te[idx]
        ts, bs = top[idx], band[idx]
        ws, wf = 1 / pi_score[idx], 1 / pi_full[idx]
        for name in NAMES:
            if name == "full_label":
                take_t, take_b = ts, bs
                pt, pb = ys[take_t].mean(), ys[take_b].mean()
                pct, pcb = pt, pb
                nct, ncb = take_t.sum(), take_b.sum()
            elif name == "approved_mask":
                take_t, take_b = ts & apps, bs & apps
                pt = ys[take_t].mean() if take_t.any() else np.nan
                pb = ys[take_b].mean() if take_b.any() else np.nan
                # Prop 4 source correction via Hajek IPW on the approved subset.
                pct = snips(ys, apps, wf, ts)
                pcb = snips(ys, apps, wf, bs)
                nct = int(np.sum(apps[ts] / pi_full[idx][ts])) if ts.any() else 0
                ncb = int(np.sum(apps[bs] / pi_full[idx][bs])) if bs.any() else 0
            elif name == "observable_mask":
                take_t, take_b = ts & obss, bs & obss
                pt = ys[take_t].mean() if take_t.any() else np.nan
                pb = ys[take_b].mean() if take_b.any() else np.nan
                pct, pcb = pt, pb
                nct, ncb = take_t.sum(), take_b.sum()
            elif name == "ips_score":
                pt = snips(ys, apps, ws, ts); pb = snips(ys, apps, ws, bs)
                pct, pcb = pt, pb
                nct = int(np.sum(apps[ts] / pi_score[idx][ts])) if ts.any() else 0
                ncb = int(np.sum(apps[bs] / pi_score[idx][bs])) if bs.any() else 0
            else:
                pt = snips(ys, apps, wf, ts); pb = snips(ys, apps, wf, bs)
                pct, pcb = pt, pb
                nct = int(np.sum(apps[ts] / pi_full[idx][ts])) if ts.any() else 0
                ncb = int(np.sum(apps[bs] / pi_full[idx][bs])) if bs.any() else 0
            raw[name]["t"].append(endpoint(pt)); raw[name]["b"].append(endpoint(pb))
            bc[name]["t"].append(jensen_endpoint(pct, nct))
            bc[name]["b"].append(jensen_endpoint(pcb, ncb))

    rows = []
    for name in NAMES:
        r, d = raw[name], bc[name]
        out = {"estimator": name}
        for tag, src in (("raw", r), ("debiased", d)):
            t = np.asarray(src["t"], float); b = np.asarray(src["b"], float)
            ok = np.isfinite(t) & np.isfinite(b)
            t, b = t[ok], b[ok]
            tlo, thi = np.quantile(t, [.025, .975])
            blo, bhi = np.quantile(b, [.025, .975])
            cl, ch = thi, blo
            out[f"{tag}_cover_lambda_star"] = float(np.mean((tlo <= truth_t) & (truth_t <= thi)))
            out[f"{tag}_cover_lambda_feas"] = float(np.mean((blo <= truth_b) & (truth_b <= bhi)))
            out[f"{tag}_certificate_nonempty"] = float(np.mean(cl < ch))
            out[f"{tag}_certificate_valid"] = float(np.mean((cl >= truth_t) & (ch <= truth_b) & (cl < ch)))
            out[f"{tag}_certificate_lo"] = float(np.median(cl))
            out[f"{tag}_certificate_hi"] = float(np.median(ch))
            out[f"{tag}_star_ci_lo"] = float(tlo)
            out[f"{tag}_star_ci_hi"] = float(thi)
            out[f"{tag}_feas_ci_lo"] = float(blo)
            out[f"{tag}_feas_ci_hi"] = float(bhi)
            out[f"{tag}_star_median"] = float(np.median(t))
            out[f"{tag}_feas_median"] = float(np.median(b))
            out[f"{tag}_star_residual_bias_pct"] = float((np.median(t) - truth_t) / truth_t * 100)
            out[f"{tag}_feas_residual_bias_pct"] = float((np.median(b) - truth_b) / truth_b * 100)
        rows.append(out)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "endpoint_coverage_debiased.csv", index=False)
    payload = {"truth_lambda_star": truth_t, "truth_lambda_feas": truth_b,
               "B": B, "corrections": "Prop5 Jensen + Prop4 Hajek source correction where applicable",
               "rows": df.to_dict(orient="records")}
    (OUT / "endpoint_coverage_debiased.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cols = ["estimator", "raw_cover_lambda_star", "raw_cover_lambda_feas", "raw_certificate_valid",
            "debiased_cover_lambda_star", "debiased_cover_lambda_feas", "debiased_certificate_valid"]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
