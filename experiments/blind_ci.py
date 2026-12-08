#!/usr/bin/env python3
"""Paired bootstrap CIs for the headline blind-recall changes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
OUT = ROOT / "results"


def ci(diff, seed=7):
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(2000)])
    return {"mean": float(diff.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "se": float(diff.std(ddof=1) / np.sqrt(len(diff)))}


def main():
    out = {}
    ex = pd.read_csv(PARENT / "refine-logs" / "EXPERIMENT_RESULTS.csv")
    d = ex[(ex.suite == "M3_beta_sweep") & (ex.system == "S4_shadow_0.2")]
    a = d[d.beta == 0.0].set_index("seed").recall_blind
    b = d[d.beta == 0.5].set_index("seed").recall_blind
    out["exploratory_model_referenced"] = ci((b - a).dropna())

    rd = pd.read_csv(PARENT / "results" / "realdata_results.csv")
    a = rd[rd.system == "S7_fusion_beta0.0"].set_index("seed").recall_blind
    b = rd[rd.system == "S7_fusion_beta0.5"].set_index("seed").recall_blind
    out["e2_model_referenced"] = ci((b - a).dropna())

    ib = pd.read_csv(PARENT / "results" / "independent_blind.csv")
    d = ib[ib.mechanism == "e2_benchmark"]
    a = d[d.system == "S4_beta0.0"].set_index("seed").recall_blind_independent
    b = d[d.system == "S4_beta0.5"].set_index("seed").recall_blind_independent
    out["e2_evaluator_referenced"] = ci((b - a).dropna())

    d = ib[ib.mechanism == "dgp_b_holdout"]
    a = d[d.system == "S4_beta0.0"].set_index("seed").recall_blind_independent
    b = d[d.system == "S4_beta0.5"].set_index("seed").recall_blind_independent
    out["mechanism_iii_evaluator_referenced"] = ci((b - a).dropna())

    mf = pd.read_csv(OUT / "dgp_c_model_free.csv")
    a = mf[mf.beta == 0.0].set_index("seed").recall_blind_modelfree
    b = mf[mf.beta == 0.5].set_index("seed").recall_blind_modelfree
    out["dgpc_model_free"] = ci((b - a).dropna())

    (OUT / "blind_ci.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
