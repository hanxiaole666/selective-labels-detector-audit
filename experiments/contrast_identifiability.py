#!/usr/bin/env python3
"""X3: sample-size condition for resolving a precision contrast."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
Z = 1.96
P = 0.15


def main():
    rows = []
    for name, d in [("benchmark contrast", 0.1170), ("approved-label contrast", 0.0998)]:
        n_eff = 4 * Z * Z * P * (1 - P) / (d * d)
        rows.append({"contrast": name, "d": d, "p": P, "z": Z,
                     "required_n_eff": n_eff, "resolvable_at_n_eff_400": bool(Z * (P * (1 - P) / 400) ** 0.5 < d / 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "contrast_identifiability.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
