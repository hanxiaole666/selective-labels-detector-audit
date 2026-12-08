#!/usr/bin/env python3
"""X1: actionable lambda window from Corollary A and Proposition 2."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
P_B = {"E2": 0.111, "Credit-g demo": 0.3333, "UCI credit": 0.4000}


def main():
    cross = pd.read_csv(OUT / "cross_domain_summary.csv")
    rows = []
    for _, r in cross.iterrows():
        lam_star = 1 / r.p_top - 1
        lam_feas = 1 / P_B[r["domain"]] - 1
        rows.append({"domain": r["domain"], "p_top": r.p_top, "p_B": P_B[r["domain"]],
                     "lambda_star": lam_star, "lambda_feas": lam_feas,
                     "width": lam_feas - lam_star, "nonempty": lam_feas > lam_star})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lambda_windows.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
