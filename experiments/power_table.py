#!/usr/bin/env python3
"""Power-based sample-size table for blind-recall contrasts."""
from __future__ import annotations

import json
from math import ceil, sqrt
from pathlib import Path

from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
P1, P2 = 0.1399, 0.0871  # evaluator-referenced E2 beta=0 vs beta=0.5
ALPHA, POWER = 0.05, 0.80
Z = norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)


def required(delta, rho):
    v1, v2 = P1 * (1 - P1), P2 * (1 - P2)
    var = v1 + v2 - 2 * rho * sqrt(v1 * v2)
    return int(ceil(Z ** 2 * var / delta ** 2))


def main():
    rows = []
    for delta in [0.02, 0.05, 0.10]:
        for rho in [0.0, 0.5, 0.8]:
            rows.append({"delta": delta, "rho": rho, "n_required": required(delta, rho)})
    df = __import__("pandas").DataFrame(rows)
    df.to_csv(OUT / "power_table.csv", index=False)
    payload = {"p1": P1, "p2": P2, "alpha": ALPHA, "power": POWER,
               "observed_e2_blind_n": 62,
               "underpowered_for_delta_0.05_rho_0.5": bool(62 < required(0.05, 0.5)),
               "table": rows}
    (OUT / "power_table.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    print(payload["underpowered_for_delta_0.05_rho_0.5"])


if __name__ == "__main__":
    main()
