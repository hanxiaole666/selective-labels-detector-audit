#!/usr/bin/env python3
"""X1: Proposition 8, equal-precision optimal allocation of labels.

Relative SE of lambda* and lambda_feas are bounded by
1/sqrt(n_top p_top(1-p_top)) and 1/sqrt(n_B p_B(1-p_B)). Equal precision
requires n_B/n_top = p_top(1-p_top) / [p_B(1-p_B)].
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


def main():
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")
    pt = float(u.loc[(u.quantity == "p_top") & (u.estimator == "full_label"), "estimate"].iloc[0])
    pb = float(u.loc[(u.quantity == "p_B") & (u.estimator == "full_label"), "estimate"].iloc[0])
    nt = int(u.loc[(u.quantity == "p_top") & (u.estimator == "full_label"), "n_labeled"].iloc[0])
    nb = int(u.loc[(u.quantity == "p_B") & (u.estimator == "full_label"), "n_labeled"].iloc[0])
    vt, vb = pt * (1 - pt), pb * (1 - pb)
    opt = vt / vb
    actual = nb / nt
    alloc = pd.read_csv(OUT / "label_budget_allocation.csv")
    e2 = alloc[alloc.domain == "E2"]
    rows = []
    for budget in sorted(e2.budget.unique()):
        sub = e2[e2.budget == budget].set_index("strategy")
        rows.append({"budget": int(budget),
                     "proportional_rel_error": float(sub.loc["proportional", "relative_error"]),
                     "top_first_rel_error": float(sub.loc["top_first", "relative_error"]),
                     "boundary_first_rel_error": float(sub.loc["boundary_first", "relative_error"])})
    payload = {"p_top": pt, "p_B": pb, "var_top": vt, "var_B": vb,
               "optimal_n_B_over_n_top": opt, "actual_n_B_over_n_top": actual,
               "shortfall_factor": opt / actual,
               "n_top": nt, "n_B": nb,
               "allocation_check": rows}

    # Mask-invariance: the same rule evaluated on masked precisions gives a
    # different ratio, and the ratio of the two ratios is exactly the factor by
    # which attenuation inflates the rule. It equals 1 iff ignorability holds.
    mt = float(u.loc[(u.quantity == "p_top") & (u.estimator == "approved_mask"), "estimate"].iloc[0])
    mb = float(u.loc[(u.quantity == "p_B") & (u.estimator == "approved_mask"), "estimate"].iloc[0])
    opt_masked = (mt * (1 - mt)) / (mb * (1 - mb))
    kappa = opt_masked / opt
    payload.update({"p_top_masked": mt, "p_B_masked": mb,
                    "optimal_ratio_masked": opt_masked, "kappa_masked_over_full": kappa,
                    "kappa_is_one_iff": "p_top_masked = p_top and p_B_masked = p_B, "
                                        "i.e. iff within-band label availability is ignorable"})
    pd.DataFrame([{"p_top": pt, "p_B": pb, "ratio": opt, "source": "full label (identified)"},
                  {"p_top": mt, "p_B": mb, "ratio": opt_masked, "source": "approved mask (observed)"}]
                 ).to_csv(OUT / "optimal_allocation_masked.csv", index=False)
    (OUT / "optimal_allocation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in payload.items() if k != "allocation_check"}]).to_csv(
        OUT / "optimal_allocation.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "optimal_allocation_check.csv", index=False)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
