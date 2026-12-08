#!/usr/bin/env python3
"""Unified one-at-a-time chain read from the canonical 50-seed cost pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
RATIO = 100


def main():
    s = pd.read_csv(OUT / "cost_nested_selection_summary.csv")
    r = s[s.ratio == RATIO].iloc[0]
    fixed_test = float(r.oracle_abstain + r.volume_abstention_loss)
    rows = [
        ("Test-label fixed-volume top-B", fixed_test, "--", "Table 3 volume reference"),
        ("+ calibration estimation", float(r.frozen_exact), float(r.frozen_exact - fixed_test), "same top-B, threshold from calibration"),
        ("+ cap enforcement", float(r.calib_topB), float(r.calib_topB - r.frozen_exact), "same threshold, cap added"),
        ("+ cost-optimised threshold", float(r.calib_opt), float(r.calib_opt - r.calib_topB), "threshold basis changed"),
        ("+ nested beta", float(r.nested), float(r.nested - r.calib_opt), "beta selected inside CV"),
    ]
    df = pd.DataFrame(rows, columns=["configuration", "cost", "delta_vs_previous", "switch"])
    df.to_csv(OUT / "reconciliation_chain.csv", index=False)
    (OUT / "reconciliation_chain.json").write_text(json.dumps({
        "ratio": RATIO, "one_at_a_time": True,
        "source": "cost_nested_selection_summary.csv, 50 seeds",
        "rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
