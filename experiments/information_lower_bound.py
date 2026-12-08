#!/usr/bin/env python3
"""Proposition 7: method-independent information lower bound for locating lambda_feas.

Derivation
----------
lambda_feas = g(p_B) = 1/p_B - 1,  g'(p) = -1/p^2.
For any regular estimator of a Bernoulli proportion, Var(p_hat) >= p(1-p)/n_B
(Cramer-Rao / Le Cam).  Delta method:

    SE(lambda_hat_feas) >= (1/p_B^2) sqrt(p_B(1-p_B)/n_B)
                         = sqrt((1-p_B)/(n_B p_B^3)).

Dividing by lambda_feas = (1-p_B)/p_B gives the RELATIVE standard error

    SE(lambda_hat_feas)/lambda_feas >= sqrt(1/(n_B p_B (1-p_B))),

hence for relative error <= eps:

    n_B >= 1 / (eps^2 p_B (1-p_B)).

The reviewer-written expression sqrt((1-p)/(n p)) omits one factor (1-p)
in the denominator after simplification; the correct bound is stricter.
"""
from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

# Authoritative p_B from the unified label-mask audit (full-label estimator).
UNIFIED = ROOT / "results" / "unified_label_mask_audit.csv"


def main() -> None:
    u = pd.read_csv(UNIFIED)
    p_b = float(u.loc[(u.quantity == "p_B") & (u.estimator == "full_label"), "estimate"].iloc[0])
    n_actual = int(u.loc[(u.quantity == "p_B") & (u.estimator == "full_label"), "n_labeled"].iloc[0])
    p_t = float(u.loc[(u.quantity == "p_top") & (u.estimator == "full_label"), "estimate"].iloc[0])
    n_top = int(u.loc[(u.quantity == "p_top") & (u.estimator == "full_label"), "n_labeled"].iloc[0])
    lam = 1 / p_b - 1

    # Proposition 6 budgets, computed rather than transcribed.
    d = p_t - p_b                      # precision gap that existence must detect
    d_lam = 1 / p_b - 1 / p_t          # endpoint gap that location must separate
    se_t = sqrt(p_t * (1 - p_t) / n_top) / p_t ** 2
    vt = p_t * (1 - p_t)
    vb = p_b * (1 - p_b)

    def n_existence(z: float) -> int:
        denom = (d / z) ** 2 - vt / n_top
        return int(ceil(vb / denom)) if denom > 0 else -1

    def n_location(z: float) -> int:
        denom = (d_lam / (2 * z) - se_t) ** 2
        return int(ceil((1 - p_b) / (p_b ** 3 * denom))) if denom > 0 else -1

    Z_POWER = 2.80   # z_0.975 + z_0.80, the power convention of the appendix table
    Z_ONE = 1.96

    rows = []
    for eps in (0.10, 0.05):
        n_correct = 1 / (eps ** 2 * p_b * (1 - p_b))
        n_reviewer = (1 - p_b) / (eps ** 2 * p_b)  # printed for traceability only
        rows.append({
            "relative_error_eps": eps,
            "p_B": p_b,
            "lambda_feas": lam,
            "n_B_required_correct": ceil(n_correct),
            "n_B_required_reviewer_formula": ceil(n_reviewer),
            "n_B_observed": n_actual,
            "shortfall_factor_correct": n_correct / n_actual,
            "se_lower_bound_at_observed_n": sqrt(1 / (n_actual * p_b * (1 - p_b))),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "information_lower_bound.csv", index=False)

    budgets = [
        {"budget": "existence (Prop 6)", "n_B": n_existence(Z_POWER),
         "z": Z_POWER, "criterion": "CI of d excludes 0"},
        {"budget": "location, decision-type (Prop 6)", "n_B": n_location(Z_POWER),
         "z": Z_POWER, "criterion": "endpoint CIs separated"},
        {"budget": "existence (Prop 6, 95% one-sided)", "n_B": n_existence(Z_ONE),
         "z": Z_ONE, "criterion": "CI of d excludes 0"},
        {"budget": "location, decision-type (Prop 6, 95% one-sided)", "n_B": n_location(Z_ONE),
         "z": Z_ONE, "criterion": "endpoint CIs separated"},
        {"budget": "location, precision-type 10% (Prop 7)",
         "n_B": int(df.loc[df.relative_error_eps == 0.10, "n_B_required_correct"].iloc[0]),
         "z": np.nan, "criterion": "relative SE of lambda_feas <= 10%"},
        {"budget": "location, precision-type 5% (Prop 7)",
         "n_B": int(df.loc[df.relative_error_eps == 0.05, "n_B_required_correct"].iloc[0]),
         "z": np.nan, "criterion": "relative SE of lambda_feas <= 5%"},
    ]
    pd.DataFrame(budgets).to_csv(OUT / "three_budget_table.csv", index=False)
    payload = {"p_B": p_b, "p_top": p_t, "lambda_feas": lam, "n_B_observed": n_actual,
               "n_top": n_top, "gap_d": d, "gap_d_lambda": d_lam, "se_lambda_star": se_t,
               "z_power": Z_POWER, "z_one_sided": Z_ONE,
               "derivation": "SE(lambda_feas)/lambda_feas >= sqrt(1/(n_B p_B (1-p_B)))",
               "rows": df.to_dict(orient="records"), "budgets": budgets}
    (OUT / "information_lower_bound.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print(json.dumps(budgets, indent=2))


if __name__ == "__main__":
    main()
