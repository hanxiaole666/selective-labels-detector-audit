#!/usr/bin/env python3
"""X2: mechanism simulation for decreasing label propensity and certification validity."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = ROOT = Path(__file__).resolve().parent.parent / "results"
Z = 1.96


def endpoint_ci(p, n, z=Z):
    if not (0 < p < 1) or n <= 1:
        return np.nan, np.nan, np.nan
    se = np.sqrt(p * (1 - p) / n)
    pl, pu = max(p - z * se, 1e-6), min(p + z * se, 1 - 1e-6)
    return 1 / p - 1, 1 / pu - 1, 1 / pl - 1


def one_cell(slope, rate, n, reps=100, seed=42):
    rng = np.random.default_rng(seed)
    top_n, band_lo, band_hi = int(.15*n), int(.29*n), int(.31*n)
    cov_t, cov_b, cert_valid, exists_cert = [], [], [], []
    for r in range(reps):
        score = rng.beta(2, 4, n)
        y = rng.binomial(1, score)
        order = np.argsort(-score)
        top = np.zeros(n, bool); top[order[:top_n]] = True
        band = np.zeros(n, bool); band[order[band_lo:band_hi]] = True
        base = np.exp(-slope * score)
        pi = np.clip(rate * base / base.mean(), 1e-3, 1)
        lab = rng.random(n) < pi
        pt_true, pb_true = y[top].mean(), y[band].mean()
        lt_true, lt_lo_true, lt_hi_true = endpoint_ci(pt_true, top.sum())
        lb_true, lb_lo_true, lb_hi_true = endpoint_ci(pb_true, band.sum())
        nt, nb = int((top & lab).sum()), int((band & lab).sum())
        if nt == 0 or nb == 0:
            cov_t.append(False); cov_b.append(False); cert_valid.append(False); exists_cert.append(False)
            continue
        pt, pb = y[top & lab].mean(), y[band & lab].mean()
        if not (0 < pt < 1 and 0 < pb < 1):
            cov_t.append(False); cov_b.append(False); cert_valid.append(False); exists_cert.append(False)
            continue
        lt, lt_lo, lt_hi = endpoint_ci(pt, nt)
        lb, lb_lo, lb_hi = endpoint_ci(pb, nb)
        cov_t.append(lt_lo <= lt_true <= lt_hi)
        cov_b.append(lb_lo <= lb_true <= lb_hi)
        cert_valid.append((lt_hi >= lt_lo_true) and (lb_lo <= lb_hi_true) and (lt_hi < lb_lo))
        exists_cert.append((pt - Z*np.sqrt(pt*(1-pt)/nt)) > (pb + Z*np.sqrt(pb*(1-pb)/nb)))
    return {"slope": slope, "rate": rate, "n": n,
            "cover_lambda_star": float(np.mean(cov_t)),
            "cover_lambda_feas": float(np.mean(cov_b)),
            "certificate_subset_valid": float(np.mean(cert_valid)),
            "existence_certified": float(np.mean(exists_cert))}


def main():
    rows = []
    for slope in [0.0, 1.0, 3.0]:
        for rate in [0.94, 0.70, 0.50]:
            for n in [5000, 20000]:
                rows.append(one_cell(slope, rate, n))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "mechanism_simulation.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
