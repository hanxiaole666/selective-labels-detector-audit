#!/usr/bin/env python3
"""Corollary C: fixed-volume upper bound on priority gain."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
N, N_RULE, BUDGET_N = 9489, 978, 1423
P_R, P_DISP = 0.2147, 0.1189


def main():
    k = min(N_RULE, BUDGET_N)
    diff = P_R - P_DISP
    rows = []
    for ratio in [1, 2, 5, 10, 100]:
        bound = (ratio + 1) / N * k * diff
        abstain_cost = (ratio * 938 + 8551) / N
        rows.append({"ratio": ratio, "k": k, "pR_minus_pdisp": diff,
                     "upper_bound_avg_cost": bound,
                     "upper_bound_pct_of_abstain_cost": bound / abstain_cost})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "corollary_c_upper_bound.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
