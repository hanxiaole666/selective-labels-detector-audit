#!/usr/bin/env python3
"""B1: the budget has an error bar, and a pilot is how you narrow it.

n_req = [eps^2 p_B (1-p_B)]^{-1} is decreasing in p_B for p_B<0.5, so the
conservative end of the confidence interval is the LOWER limit, not the upper
one: a planner who uses the upper limit under-budgets. This script reports the
interval for each target, and the interval a pilot of n_p band labels would
leave, so that "buy 3,907" becomes "buy between X and Y, and here is how much
a pilot narrows it".
"""
from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
EPS = [0.20, 0.10, 0.05]
PILOTS = [30, 50, 100, 200, 400]


def n_req(p, eps):
    return int(ceil(1 / (eps ** 2 * p * (1 - p))))


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 1e-9), min(c + h, 1 - 1e-9)


def main():
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")
    r = u.loc[(u.quantity == "p_B") & (u.estimator == "full_label")].iloc[0]
    p, n = float(r.estimate), int(r.n_labeled)
    lo, hi = float(r.ci_lo), float(r.ci_hi)

    rows = []
    for eps in EPS:
        rows.append({"target_eps": eps, "p_B_point": p, "p_B_lo": lo, "p_B_hi": hi,
                     "n_at_point": n_req(p, eps),
                     "n_at_lower_p": n_req(lo, eps),      # conservative end
                     "n_at_upper_p": n_req(hi, eps),      # optimistic end
                     "planning_range": n_req(lo, eps) - n_req(hi, eps),
                     "ratio_conservative_to_optimistic": n_req(lo, eps) / n_req(hi, eps),
                     "infeasible_at_both_ends": bool(n_req(hi, eps) > n)})
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "budget_interval.csv", index=False)

    pilot = []
    for np_ in PILOTS:
        lo_p, hi_p = wilson(p, np_)
        pilot.append({"pilot_labels": np_, "ci_lo": lo_p, "ci_hi": hi_p,
                      "ci_width": hi_p - lo_p,
                      "n_at_lower_p_5pct": n_req(lo_p, 0.05),
                      "n_at_upper_p_5pct": n_req(hi_p, 0.05),
                      "budget_ratio_5pct": n_req(lo_p, 0.05) / n_req(hi_p, 0.05),
                      "n_at_lower_p_10pct": n_req(lo_p, 0.10),
                      "n_at_upper_p_10pct": n_req(hi_p, 0.10)})
    pil = pd.DataFrame(pilot)
    pil.to_csv(OUT / "pilot_planning.csv", index=False)
    (OUT / "budget_interval.json").write_text(json.dumps({
        "p_B": p, "n_B": n, "ci": [lo, hi],
        "note": "requirement decreases in p_B below 0.5, so the conservative budget uses the lower limit",
        "targets": tab.to_dict(orient="records"),
        "pilot": pil.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(tab.round(3).to_string(index=False))
    print()
    print(pil.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
