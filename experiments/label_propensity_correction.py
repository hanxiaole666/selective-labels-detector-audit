#!/usr/bin/env python3
"""X1/X2: correct the propensity from approval to label observability."""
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

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
BUDGET = 0.15
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}


def main():
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    app_tr = tr.approved.to_numpy(bool)
    obs_tr = tr.observable.to_numpy(bool)
    ytr, yte = tr.y_true.to_numpy(int), te.y_true.to_numpy(int)
    app_te = te.approved.to_numpy(bool)
    obs_te = te.observable.to_numpy(bool)

    score_model = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    s_tr = np.asarray(predict_logistic(score_model, Xtr)).reshape(-1, 1)
    s_te = np.asarray(predict_logistic(score_model, Xte)).reshape(-1, 1)

    # Correct propensity is label observability, not approval.
    # Operational label availability is approval. `observable` is a benchmark outcome field.
    pi_model = LogisticRegression(max_iter=1000).fit(s_tr, app_tr)
    pi_te = np.clip(pi_model.predict_proba(s_te)[:, 1], 1e-3, 1 - 1e-3)

    cut = float(np.quantile(s_te.ravel(), 1 - BUDGET))
    funded = s_te.ravel() >= cut
    band = funded & (s_te.ravel() < cut + 0.01)

    def snips(mask):
        take = mask & app_te
        w = 1 / pi_te[take]
        return float(np.sum(yte[take] * w) / np.sum(w)) if take.any() else np.nan

    rows = []
    for name, mask in [("p_top", funded), ("p_B", band), ("contrast", None)]:
        if name == "contrast":
            full = rows[0]["full"] - rows[1]["full"]
            naive = rows[0]["naive_observed"] - rows[1]["naive_observed"]
            corrected = rows[0]["ips_label"] - rows[1]["ips_label"]
        else:
            full = float(yte[mask].mean())
            naive = float(yte[mask & obs_te].mean())
            corrected = snips(mask)
        rows.append({"quantity": name, "full": full, "naive_observed": naive,
                     "ips_label": corrected,
                     "bias_naive": naive - full, "bias_ips_label": corrected - full})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "label_propensity_correction.csv", index=False)

    # Ten-bin label-rate curve by score.
    bins = np.quantile(s_te.ravel(), np.linspace(0, 1, 11))
    bins[0], bins[-1] = -np.inf, np.inf
    dec = pd.DataFrame({"score": s_te.ravel(), "observed": app_te.astype(int)})
    dec["bin"] = pd.cut(dec.score, bins=bins, labels=False, include_lowest=True)
    curve = dec.groupby("bin").agg(score_mean=("score", "mean"),
                                   label_rate=("observed", "mean"), n=("observed", "size")).reset_index()
    curve.to_csv(OUT / "label_rate_by_score.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(curve.bin + 1, curve.label_rate, "o-", color="#1F4E79")
    ax.set_xlabel("score decile (1 = lowest)"); ax.set_ylabel("label observation rate")
    ax.set_title("Label observability decreases with score"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig21_label_rate.png", dpi=200)
    plt.close(fig)

    payload = {
        "label_availability_definition": "approved (operational label acquisition)",
        "benchmark_observable_rate": float(obs_te.mean()),
        "min_pi_L_test": float(pi_te.min()),
        "pi_L_at_top_budget": float(pi_te[funded].mean()),
        "approval_rate_funded": float(app_te[funded].mean()),
        "approval_rate_rule_hit": float(app_te[(te.worst_dpd_6m.to_numpy(float) >= 2)].mean()),
        "note": "pi_L is P(approved | score), the operational label-availability propensity. `observable` is only a benchmark outcome field. Corrected values use SNIPS with 1/pi_L.",
    }
    (OUT / "label_propensity_correction.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(df.round(4).to_string(index=False))
    print(curve.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
