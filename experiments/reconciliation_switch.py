#!/usr/bin/env python3
"""Toggle table explaining the v5-to-current ratio-100 cost change."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
OUT = ROOT / "results"


def main():
    rd = pd.read_csv(PARENT / "results" / "realdata_results.csv")
    s7 = rd[rd.system == "S7_fusion_beta0.0"].iloc[0]
    n_pos, n_test = 938, 9489
    exact = 100 * n_pos * (1 - s7.recall_overall) / n_test + (n_test - n_pos) * s7.benign_fpr / n_test
    cap0 = pd.read_csv(OUT / "cost_identified_v2.csv")
    cap0 = cap0[(cap0["lambda"] == 1) & (cap0.ratio == 100) & (cap0.beta == 0)].cost.mean()
    nested = pd.read_csv(OUT / "cost_nested_selection_summary.csv")
    nested_cost = float(nested[nested.ratio == 100].nested.iloc[0])
    oracle = float(nested[nested.ratio == 100].oracle_abstain.iloc[0])

    rows = [
        {"configuration": "v5 frozen top-B beta=0", "reference": "frozen calibration top-B", "cap_enforced": False, "beta_selected": False, "cost": exact},
        {"configuration": "cap + calibration threshold", "reference": "frozen calibration top-B", "cap_enforced": True, "beta_selected": False, "cost": cap0},
        {"configuration": "nested beta + calibration threshold", "reference": "frozen calibration top-B", "cap_enforced": True, "beta_selected": True, "cost": nested_cost},
        {"configuration": "test-label abstain oracle", "reference": "unconstrained cost oracle", "cap_enforced": False, "beta_selected": False, "cost": oracle},
    ]
    df = pd.DataFrame(rows)
    df["delta_vs_previous"] = df.cost.diff()
    df.to_csv(OUT / "reconciliation_switch.csv", index=False)
    (OUT / "reconciliation_switch.json").write_text(json.dumps({"ratio": 100, "rows": rows}, indent=2), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
