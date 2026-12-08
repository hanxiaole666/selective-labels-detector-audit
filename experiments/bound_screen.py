#!/usr/bin/env python3
"""X2: evaluate the screening bound as a noise-floor classifier."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
DELTAS = [0.0005, 0.001, 0.002]


def main():
    b = pd.read_csv(OUT / "beta_conditional_bound.csv").dropna(
        subset=["observed_cost_lambda1", "bound_cost_lambda1"])
    rows = []
    for delta in DELTAS:
        # Screen predicts "no scan" when bound < delta.
        # Truth is "no material effect" when |observed cost| < delta.
        pred_no_effect = b.bound_cost_lambda1 < delta
        truth_no_effect = b.observed_cost_lambda1.abs() < delta
        tp = int((truth_no_effect & pred_no_effect).sum())
        tn = int((~truth_no_effect & ~pred_no_effect).sum())
        fp = int((~truth_no_effect & pred_no_effect).sum())
        fn = int((truth_no_effect & ~pred_no_effect).sum())
        rows.append({"delta": delta,
                     "specificity_no_scan": tp / (tp + fn) if tp + fn else None,
                     "sensitivity_effect": tn / (tn + fp) if tn + fp else None,
                     "N00_no_effect_no_scan": tp, "N01_no_effect_scan": fn,
                     "N10_effect_no_scan": fp, "N11_effect_scan": tn})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bound_screen_metrics.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
