#!/usr/bin/env python3
"""B2: put the screen on a loss-asymmetric operating point.

Two errors are not comparable. A false pass issues a certificate that is wrong,
which is the outcome the whole paper is built to prevent. A false flag costs one
new boundary sample bought at random, because the remedy for a flagged
configuration is Proposition 9 rather than a correction.

The script therefore reports, for a grid of ESS thresholds:
  * sensitivity, specificity, and P(biased | certificate issued);
  * expected loss under a cost ratio R = cost(false pass) / cost(false flag),
    with the false-flag cost normalised to one random boundary sample;
  * the threshold that minimises expected loss for each R, so the reader can see
    where the current operating point sits and why.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
ESS_GRID = [50, 75, 100, 125, 150, 175, 200, 250, 300, 400]
SHIFT_MAX = 0.50
COST_RATIOS = [1, 2, 5, 10, 25, 50, 100]


def main():
    df = pd.read_csv(OUT / "diagnostic_confusion.csv")
    biased = df.bias_pct.abs() > 10
    n_bias, n_ign = int(biased.sum()), int((~biased).sum())

    rows = []
    for t in ESS_GRID:
        flag = (df.ess_ff < t) | (df.shift_ff_vs_score > SHIFT_MAX)
        tp = int((flag & biased).sum()); fn = int((~flag & biased).sum())
        fp = int((flag & ~biased).sum()); tn = int((~flag & ~biased).sum())
        passed = int((~flag).sum())
        rows.append({"ess_min": t, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                     "sensitivity": tp / max(n_bias, 1),
                     "specificity": tn / max(n_ign, 1),
                     "false_pass_rate": fn / max(n_bias, 1),
                     "p_biased_given_certificate": fn / passed if passed else np.nan,
                     "certificates_issued": passed})
    curve = pd.DataFrame(rows)

    # Expected loss with cost(false pass) = R samples, cost(false flag) = 1 sample.
    for r in COST_RATIOS:
        curve[f"loss_R{r}"] = r * curve.fn + 1 * curve.fp
    best = {}
    for r in COST_RATIOS:
        i = int(curve[f"loss_R{r}"].idxmin())
        best[r] = {"ess_min": int(curve.loc[i, "ess_min"]),
                   "loss": float(curve.loc[i, f"loss_R{r}"]),
                   "sensitivity": float(curve.loc[i, "sensitivity"]),
                   "specificity": float(curve.loc[i, "specificity"])}

    curve.to_csv(OUT / "screen_operating.csv", index=False)
    (OUT / "screen_operating.json").write_text(json.dumps({
        "n_biased": n_bias, "n_ignorable": n_ign, "shift_max": SHIFT_MAX,
        "loss_model": "loss = R * false_passes + false_flags, R = cost(wrong certificate) / "
                      "cost(one new random boundary sample)",
        "optimum_by_ratio": best,
        "deployed_threshold": 100,
        "rows": curve.to_dict(orient="records")}, indent=2), encoding="utf-8")
    cols = ["ess_min", "sensitivity", "specificity", "p_biased_given_certificate",
            "certificates_issued", "loss_R5", "loss_R10", "loss_R50"]
    print(curve[cols].round(3).to_string(index=False))
    print("\noptimal ESS threshold by cost ratio:")
    for r, v in best.items():
        print(f"  R={r:>4}: ESS={v['ess_min']:>3}  sens={v['sensitivity']:.2f}  spec={v['specificity']:.2f}")


if __name__ == "__main__":
    main()
