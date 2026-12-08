#!/usr/bin/env python3
"""X4: deployment table mapping top precision to break-even cost ratio."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
N_POS, N_NEG = 938, 8551
MAP = {
    "D1 stale": "S1_model_only",
    "D2 rule-first": "S2_rule_first_serial",
    "D3 refreshed": "S4_observable_p0.2",
    "D4 fusion": "S7_fusion_beta0.25",
}


def main():
    rd = pd.read_csv(ROOT.parent / "results" / "realdata_results.csv")
    rows = []
    for name, system in MAP.items():
        r = rd[rd.system == system].iloc[0]
        tp = N_POS * r.recall_overall
        fp = N_NEG * r.benign_fpr
        p_top = tp / (tp + fp)
        rows.append({"detector": name, "tp": tp, "fp": fp, "top_precision": p_top,
                     "lambda_star": 1 / p_top - 1, "blind_recall": r.recall_blind})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "deployment_table.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
