#!/usr/bin/env python3
"""B4/X3: g_min is not free -- map the cost ratio to a decision gap.

Corollary A gives p_req(lambda) = 1/(1+lambda), so the break-even lambda of a
detector with top-band precision p is lambda_star = 1/p - 1. If the decision is
taken at cost ratio lam, the smallest gap of interest is therefore

    g_min(lam) = lambda_feas - lam,

not a freely declared number. This script maps lam -> g_min -> n_B at the
paper's 80% power convention and states feasibility against the finite band.
"""
from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
Z_ALPHA = 1.96
Z = Z_ALPHA + float(norm.ppf(0.80))
LAMBDAS = [1, 2, 3, 4, 5, 6, 7]


def main():
    dt = pd.read_csv(OUT / "decision_tier.csv")
    r = dt[dt.domain == "E2"].iloc[0]
    p_b, lam_feas, se_t, n_pop = float(r.p_B), float(r.lambda_feas), float(r.se_top), int(r.n_B)
    rows = []
    for lam in LAMBDAS:
        p_req = 1 / (1 + lam)
        g = lam_feas - lam
        if g <= 0:
            rows.append({"cost_ratio": lam, "p_required": p_req, "g_min": g,
                         "eps_dec": np.nan, "n_B_required": -1, "feasible": False})
            continue
        v = (g / Z) ** 2 - se_t ** 2
        se_b = sqrt(v) if v > 0 else np.nan
        eps = se_b / lam_feas
        n = int(ceil(1 / (eps ** 2 * p_b * (1 - p_b)))) if np.isfinite(eps) else -1
        rows.append({"cost_ratio": lam, "p_required": p_req, "g_min": g,
                     "eps_dec": eps, "n_B_required": n, "feasible": bool(0 < n <= n_pop)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cost_ratio_gap.csv", index=False)

    # Detector families: what cost ratio can each support, and what does it cost to decide?
    dep = pd.read_csv(OUT / "deployment_table.csv")
    det = []
    for _, d in dep.iterrows():
        lam_star = float(d.lambda_star)
        g = lam_feas - lam_star
        v = (g / Z) ** 2 - se_t ** 2
        se_b = sqrt(v) if v > 0 else np.nan
        eps = se_b / lam_feas if np.isfinite(se_b) else np.nan
        n = int(ceil(1 / (eps ** 2 * p_b * (1 - p_b)))) if np.isfinite(eps) else -1
        det.append({"detector": d.detector, "top_precision": float(d.top_precision),
                    "lambda_star": lam_star, "g_min": g, "eps_dec": eps,
                    "n_B_required": n, "feasible_at_190": bool(0 < n <= n_pop)})
    dd = pd.DataFrame(det)
    dd.to_csv(OUT / "cost_ratio_detectors.csv", index=False)
    (OUT / "cost_ratio_gap.json").write_text(json.dumps({
        "z": Z, "p_B": p_b, "lambda_feas": lam_feas, "N_B": n_pop,
        "mapping": df.to_dict(orient="records"),
        "detectors": dd.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(df.round(4).to_string(index=False))
    print()
    print(dd.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
