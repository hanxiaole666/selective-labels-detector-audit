#!/usr/bin/env python3
"""X1: overlap omega as the identifiability boundary for label-free arbitrage."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OMEGAS = np.round(np.linspace(0.0, 1.0, 11), 2)
TARGETS = [0.3, 0.5, 0.7]


def e2_curve():
    d = pd.read_csv(OUT / "out_of_sample_calibration.csv")
    d = d.dropna(subset=["p_add_prob", "p_disp_prob"])
    d["omega"] = d.coverage.clip(0.01, 0.99)
    d["sign_match"] = (np.sign(d.p_add_prob - d.p_disp_prob) == np.sign(d.observed_delta_tp)).astype(float)
    rows = []
    for target in TARGETS:
        w_hit = target / d.omega
        w_non = (1 - target) / (1 - d.omega)
        # Coverage is used as the cell-level proxy for omega.
        w = w_hit
        rows.append({"domain": "E2 reweighted", "omega": target,
                     "sign_agreement": float(np.average(d.sign_match, weights=w)),
                     "n": int(len(d))})
    return pd.DataFrame(rows)


def dgpc_curve():
    rows = []
    rng = np.random.default_rng(7)
    for omega in OMEGAS:
        matches = []
        for seed in range(20):
            r = np.random.default_rng(seed + 1000)
            n = 3000
            X = r.normal(size=(n, 6))
            beta = np.array([1.0, -0.6, 0.5, 0.0, 0.3, -0.2])
            p = 1 / (1 + np.exp(-X @ beta))
            y = r.binomial(1, p)
            # Blind set is the approved set. Rule overlap with blind set is omega.
            A = r.binomial(1, 0.5, n).astype(bool)
            R = np.zeros(n, dtype=bool)
            R[A] = r.binomial(1, omega, A.sum()).astype(bool)
            R[~A] = r.binomial(1, 0.05, (~A).sum()).astype(bool)
            if R.sum() < 10 or A.sum() < 50:
                continue
            # Calibrated score trained only on accepted labels.
            m = LogisticRegression(max_iter=500).fit(X[A], y[A])
            score = m.predict_proba(X)[:, 1]
            cut = np.quantile(score[A], 0.85)
            d0 = score >= cut
            pr = score + 0.05 * R * (1 - score)
            cut_pr = np.quantile(pr, 0.85)
            db = pr >= cut_pr
            add, disp = db & ~d0, d0 & ~db
            if not add.any() or not disp.any():
                continue
            true_gap = y[add].mean() - y[disp].mean()
            cal_gap = score[add].mean() - score[disp].mean()
            matches.append(float(np.sign(true_gap) == np.sign(cal_gap)))
        rows.append({"domain": "DGP-C", "omega": float(omega),
                     "sign_agreement": float(np.mean(matches)) if matches else np.nan,
                     "n": len(matches)})
    return pd.DataFrame(rows)


def main():
    e2 = e2_curve(); sim = dgpc_curve()
    df = pd.concat([e2, sim], ignore_index=True)
    df.to_csv(OUT / "omega_identifiability.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for domain, d in df.groupby("domain"):
        ax.plot(d.omega, d.sign_agreement, "o-", label=domain)
    ax.axhline(0.5, color="grey", ls="--", label="random sign")
    ax.set_xlabel("overlap omega"); ax.set_ylabel("label-free sign agreement")
    ax.legend(frameon=False, fontsize=9); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(OUT.parent / "figures" / "fig20_omega_map.png", dpi=200)
    plt.close(fig)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
