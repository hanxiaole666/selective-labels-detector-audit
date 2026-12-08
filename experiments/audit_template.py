#!/usr/bin/env python3
"""Demonstration template for the modular audit protocol on E2.

Run after cost_identification.py and dgp_c_model_free.py. It prints the four
protocol outputs from stored result files; it does not re-run experiments.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def main():
    cost = pd.read_csv(R / "cost_identified_summary.csv")
    modelfree = pd.read_json(R / "dgp_c_model_free.json")
    decomp = pd.read_csv(R / "realdata_results.csv") if (R / "realdata_results.csv").exists() else None
    print("Instrument 1: blind definitions -> main.tex Table 3")
    print("Instrument 2: cost ratio -> beta and saturation -> cost_identified_summary.csv")
    print(cost.to_string(index=False))
    print("Instrument 3: row/label decomposition -> main.tex Table 8")
    print("Instrument 4: model-free blind set and metric diagnostics")
    print(pd.DataFrame(modelfree["results"]).to_string(index=False))
    print("Pass/fail: report budget regime, blind geometry, cost boundary and CIs.")


if __name__ == "__main__":
    main()
