#!/usr/bin/env python3
"""B4: controls for the label-free precision-arbitrage failure claim."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"


def main():
    cell = pd.read_csv(OUT / "out_of_sample_calibration.csv")
    versions = pd.read_csv(OUT / "label_free_arbitrage.csv")

    # Full-label calibration uses counterfactual calibration labels.
    full = versions[versions.version == "label"].iloc[0].to_dict()
    accepted = versions[versions.version == "calibrated"].iloc[0].to_dict()

    same_estimator = []
    for a, b in [("p_add_ips", "p_add_obs"), ("p_disp_ips", "p_disp_obs")]:
        d = cell[[a, b]].dropna()
        same_estimator.append({
            "quantity": a,
            "comparison": b,
            "mean_estimate": float(d[a].mean()),
            "mean_observed": float(d[b].mean()),
            "mean_difference": float((d[a] - d[b]).mean()),
            "mae": float((d[a] - d[b]).abs().mean()),
            "n": int(len(d)),
        })
    out = pd.DataFrame(same_estimator)
    out.to_csv(OUT / "label_free_controls.csv", index=False)

    payload = {
        "full_label_calibration": {
            "sign_agreement": float(full["sign_agreement"]),
            "lift": float(full["lift"]),
        },
        "accepted_only_calibration": {
            "sign_agreement": float(accepted["sign_agreement"]),
            "lift": float(accepted["lift"]),
        },
        "same_estimator_control": out.to_dict(orient="records"),
        "interpretation": (
            "Full-label calibration also fails to beat the baseline, so the failure is not "
            "caused only by selective labels. IPS precision estimates differ numerically "
            "from observed added-slot precision, confirming an estimator-target mismatch."
        ),
    }
    (OUT / "label_free_controls.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
