#!/usr/bin/env python3
"""B3/X2: certification frontier on real data, one row per domain.

The frontier is the attainable relative precision at the boundary band,
eps*(d) = [n_B p_B (1 - p_B)]^(-1/2), together with the band size needed to
reach 20%, 10% and 5%. Every row uses real labels at the paper's band
definition (ranks 29-31% of the score), so the question "can this domain be
certified?" is answered on data rather than on a simulation.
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
LEVELS = [0.20, 0.10, 0.05]


def eps_star(n_b, p_b):
    return float(1 / np.sqrt(n_b * p_b * (1 - p_b)))


def n_needed(p_b, eps):
    return int(np.ceil(1 / (eps ** 2 * p_b * (1 - p_b))))


def band_of(score, lo=0.29, hi=0.31):
    n = len(score)
    order = np.argsort(-score)
    b = np.zeros(n, bool)
    b[order[int(lo * n):int(hi * n)]] = True
    return b


def row(domain, n_b, p_b, note):
    out = {"domain": domain, "n_B": int(n_b), "p_B": float(p_b),
           "eps_star_pct": eps_star(n_b, p_b) * 100, "note": note}
    for lv in LEVELS:
        out[f"n_for_{int(lv*100)}pct"] = n_needed(p_b, lv)
        out[f"shortfall_{int(lv*100)}pct"] = n_needed(p_b, lv) / n_b
    out["reaches_20pct"] = bool(eps_star(n_b, p_b) <= 0.20)
    out["reaches_10pct"] = bool(eps_star(n_b, p_b) <= 0.10)
    out["reaches_5pct"] = bool(eps_star(n_b, p_b) <= 0.05)
    return out


def main():
    rows = []
    # E2
    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    yte = te.y_true.to_numpy(int); ytr = tr.y_true.to_numpy(int)
    app_tr = tr.approved.to_numpy(bool)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    band = band_of(np.asarray(predict_logistic(sm, Xte)))
    rows.append(row("E2 boundary band", band.sum(), yte[band].mean(),
                    "full-label outcome field"))
    obs = te.observable.to_numpy(bool)
    rows.append(row("E2 boundary band, observable", (band & obs).sum(),
                    yte[band & obs].mean(), "benchmark outcome flag"))

    # UCI
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m2 = LogisticRegression(max_iter=1000).fit(Xtr2, ytr2)
    band2 = band_of(m2.predict_proba(Xte2)[:, 1])
    rows.append(row("UCI boundary band", band2.sum(), yte2[band2].mean(),
                    "simulated approval, full labels"))

    # credit-g
    try:
        from sklearn.datasets import fetch_openml
        cg = fetch_openml(name="credit-g", version=1, as_frame=True).frame
        ycg = (cg["class"].astype(str) == "bad").to_numpy(int)
        Xcg = pd.get_dummies(cg.drop(columns=["class"]), dummy_na=True, dtype=float)
        Xtr3, Xte3, ytr3, yte3 = train_test_split(Xcg, ycg, test_size=.4,
                                                  random_state=SEED, stratify=ycg)
        m3 = LogisticRegression(max_iter=3000).fit(Xtr3, ytr3)
        band3 = band_of(m3.predict_proba(Xte3)[:, 1])
        rows.append(row("credit-g boundary band", band3.sum(), yte3[band3].mean(),
                        "20 rows at 2% of the test split; band too small to certify"))
    except Exception as e:  # pragma: no cover - network dependent
        rows.append({"domain": "credit-g boundary band", "n_B": 0, "p_B": np.nan,
                     "eps_star_pct": np.nan, "note": f"unavailable: {e}"})

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "certification_frontier.csv", index=False)
    (OUT / "certification_frontier.json").write_text(json.dumps({
        "definition": "eps_star = [n_B p_B (1-p_B)]^(-1/2) at bands of ranks 29-31%",
        "levels": LEVELS, "rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    cols = ["domain", "n_B", "p_B", "eps_star_pct", "n_for_20pct", "n_for_10pct",
            "n_for_5pct", "reaches_20pct", "reaches_5pct"]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
