#!/usr/bin/env python3
"""B2/B3/B4: declared-gap decision tier, one power convention, error rates.

Three fixes to the decision tier.

1. One power convention. The separation statistic is
   Z = (lambda_feas - lambda_star)/sqrt(SE_b^2 + SE_t^2), rejected at Z > 1.96.
   Power pi requires Z = 1.96 + z_pi, so the required boundary standard error is
   SE_b <= sqrt((g/z)^2 - SE_t^2) and the budget follows from
   SE_b/lambda_feas = sqrt(1/(n_B p_B (1-p_B))). The earlier version mixed a
   linear sum of standard errors into epsilon_dec with a quadrature power
   calculation; everything here uses quadrature.

2. The gap is declared, not observed. g_min is the smallest gap the decision
   maker cares about and is an input to the protocol. Using the realised gap is
   circular because it is only known after the labels are bought.

3. The screen's pass-side error. NPV and PPV are computed on the 21-configuration
   grid; the fraction of issued certificates that are invalid is the number the
   Output 3 rule has to state.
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
POWERS = [0.50, 0.68, 0.80, 0.95]
GAPS = [0.2, 0.3, 0.5]


def solve_n(p_b, lam_b, se_t, g, power):
    z = Z_ALPHA + float(norm.ppf(power))
    v = (g / z) ** 2 - se_t ** 2
    if v <= 0:
        return -1, np.nan
    se_b = sqrt(v)
    eps = se_b / lam_b
    return int(ceil(1 / (eps ** 2 * p_b * (1 - p_b)))), eps


def power_at(p_b, lam_b, se_t, gap, n_b):
    eps = sqrt(1 / (n_b * p_b * (1 - p_b)))
    se_b = eps * lam_b
    z = gap / sqrt(se_b ** 2 + se_t ** 2)
    return float(norm.cdf(z - Z_ALPHA))


def main():
    dt = pd.read_csv(OUT / "decision_tier.csv")
    rows, grid = [], []
    for _, r in dt.iterrows():
        p_b, lam_b, lam_t = float(r.p_B), float(r.lambda_feas), float(r.lambda_star)
        se_t = float(r.se_top)
        gap = lam_b - lam_t
        n_b = int(r.n_B)
        out = {"domain": r.domain, "n_B_available": n_b, "p_B": p_b,
               "lambda_feas": lam_b, "lambda_star": lam_t,
               "gap_observed": gap, "gap_over_lambda": gap / lam_b,
               "power_at_available": power_at(p_b, lam_b, se_t, gap, n_b)}
        for pw in POWERS:
            n, eps = solve_n(p_b, lam_b, se_t, gap, pw)
            out[f"n_for_power_{int(pw*100)}"] = n
            out[f"eps_for_power_{int(pw*100)}"] = eps
        rows.append(out)
        for g_rel in GAPS:
            for pw in [0.50, 0.80, 0.95]:
                g = g_rel * lam_b
                n, eps = solve_n(p_b, lam_b, se_t, g, pw)
                grid.append({"domain": r.domain, "g_min_over_lambda": g_rel,
                             "g_min": g, "power": pw, "z": Z_ALPHA + float(norm.ppf(pw)),
                             "eps": eps, "n_B_required": n,
                             "reachable_at_available": bool(n > 0 and n <= n_b)})

    power = pd.DataFrame(rows)
    power.to_csv(OUT / "decision_power_points.csv", index=False)
    declared = pd.DataFrame(grid)
    declared.to_csv(OUT / "declared_gap_tier.csv", index=False)

    conf = pd.read_csv(OUT / "diagnostic_confusion.csv")
    biased = conf.bias_pct.abs() > 10
    # deployed threshold is 175; for the B4 arithmetic use the 100-threshold grid
    # that produced the 2x2 confusion matrix in the paper.
    flag100 = (conf.ess_ff < 100) | (conf.shift_ff_vs_score > 0.50)
    tp = int((flag100 & biased).sum()); fn = int((~flag100 & biased).sum())
    fp = int((flag100 & ~biased).sum()); tn = int((~flag100 & ~biased).sum())
    rates = {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
             "npv": tn / (tn + fn), "ppv": tp / (tp + fp),
             "p_invalid_given_certificate": fn / (fn + tn),
             "certificates_issued": fn + tn}
    (OUT / "certificate_error_rates.json").write_text(json.dumps(rates, indent=2), encoding="utf-8")
    (OUT / "declared_gap_tier.json").write_text(json.dumps({
        "convention": "Z = gap/sqrt(SE_b^2+SE_t^2), reject at 1.96; power pi uses z=1.96+z_pi",
        "z_alpha": Z_ALPHA, "powers": POWERS, "declared_gaps": GAPS,
        "power_points": power.to_dict(orient="records"),
        "declared_grid": declared.to_dict(orient="records"),
        "certificate_error_rates": rates}, indent=2), encoding="utf-8")
    cols = ["domain", "n_B_available", "power_at_available", "n_for_power_50",
            "n_for_power_80", "n_for_power_95"]
    print(power[cols].round(3).to_string(index=False))
    print("\ndeclared-gap grid (E2):")
    print(declared[declared.domain == "E2"][["g_min_over_lambda", "power", "eps",
                                             "n_B_required", "reachable_at_available"]].round(3).to_string(index=False))
    print("\ncertificate error rates:", rates)


if __name__ == "__main__":
    main()
