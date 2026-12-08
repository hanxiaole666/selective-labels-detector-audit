#!/usr/bin/env python3
"""Measure the sufficient overlap statistic P(rule hit | blind fraud)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    RULE_COL, RULE_THRESHOLD, build_features, load_split,
)

OUT = ROOT / "results"
train = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
test = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
Xtr, cols, fill = build_features(train)
Xte, _, _ = build_features(test, feature_cols=cols, fill_values=fill)
y = test["y_true"].to_numpy(int)
rule = test[RULE_COL].to_numpy(float) >= RULE_THRESHOLD

# Model-referenced blind fraud: by definition r=0, so overlap is exactly zero.
model_ref_overlap = 0.0

# Evaluator-referenced nominal blind fraud: GBDT low-score fraud, rule may fire.
app = train["approved"].to_numpy(bool)
yfit = train["y_true"].to_numpy(int)
gbm = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.08,
                                     max_leaf_nodes=15, random_state=1)
gbm.fit(Xtr[app], yfit[app])
score = gbm.predict_proba(Xte)[:, 1]
cut = float(np.quantile(score[~rule], 0.15))
eval_blind = (y == 1) & (score <= cut)
eval_overlap = float(rule[eval_blind].mean())

scan = pd.read_csv(OUT / "dgp_c_overlap_scan.csv")
dgp = scan[(scan.q == 85)].groupby("shift").overlap.mean().round(4).to_dict()

payload = {
    "E2_model_referenced": model_ref_overlap,
    "E2_evaluator_referenced": eval_overlap,
    "E2_evaluator_blind_n": int(eval_blind.sum()),
    "DGP_C_by_shift": {str(k): float(v) for k, v in dgp.items()},
}
(OUT / "overlap_statistics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
