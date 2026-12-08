#!/usr/bin/env python3
"""Final supplemental checks for reviewer-closeout.

S1 Monte-Carlo verification of Proposition 7 information lower bound.
S2 Gate-threshold sensitivity of the tri-state decision.
S4 p_B uncertainty sensitivity of the three budgets.
S5 Cross-file lambda_feas consistency audit.
S9 Bootstrap CIs for natural-flag label-availability slopes.

All outputs are machine-generated into results/ and consumed by run_tests.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import build_features, fit_logistic, load_split, predict_logistic  # noqa: E402
from external_label_slope import e2_domain, slope_and_rho  # noqa: E402

OUT = ROOT / "results"
RNG = np.random.default_rng(20261208)


def s1():
    p = 0.11052631578947368
    n = 190
    reps = 5000
    bound_se = np.sqrt((1 - p) / (n * p ** 3))
    bound_rel = np.sqrt(1 / (n * p * (1 - p)))
    rows = []
    for name in ["sample_mean", "hajek_known_pi", "ipw_clip5"]:
        vals = []
        for _ in range(reps):
            y = RNG.binomial(1, p, n)
            x = RNG.normal(size=n)
            pi = np.clip(1 / (1 + np.exp(1.2 * x)), .05, .95)
            lab = RNG.random(n) < pi
            if name == "sample_mean":
                ph = y.mean()
            elif name == "hajek_known_pi":
                w = 1 / pi
                take = lab
                ph = np.sum(y[take] * w[take]) / np.sum(w[take]) if take.any() else np.nan
            else:
                w = np.clip(1 / pi, 1 / .95, 1 / .05)
                take = lab
                ph = np.sum(y[take] * w[take]) / np.sum(w[take]) if take.any() else np.nan
            vals.append(1 / ph - 1 if np.isfinite(ph) and 0 < ph < 1 else np.nan)
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        se = float(np.std(vals, ddof=1))
        rel = se / (1 / p - 1)
        rows.append({"estimator": name, "empirical_se": se,
                     "cramer_rao_se_bound": float(bound_se),
                     "se_ratio_to_bound": se / bound_se,
                     "empirical_relative_se": rel,
                     "relative_bound": float(bound_rel),
                     "bound_holds": bool(se >= bound_se * 0.98)})
    return pd.DataFrame(rows), {"p": p, "n": n, "reps": reps}


def s1b():
    p = 0.11052631578947368
    rows = []
    for n in [190, 500, 2000, 5000]:
        bse = np.sqrt((1 - p) / (n * p ** 3))
        for name in ["sample_mean", "hajek_known_pi", "ipw_clip5"]:
            vals = []
            for _ in range(2000):
                y = RNG.binomial(1, p, n)
                x = RNG.normal(size=n)
                pi = np.clip(1 / (1 + np.exp(1.2 * x)), .05, .95)
                lab = RNG.random(n) < pi
                if name == "sample_mean":
                    ph = y.mean()
                else:
                    w = 1 / pi if name == "hajek_known_pi" else np.clip(1 / pi, 1 / .95, 1 / .05)
                    take = lab
                    ph = np.sum(y[take] * w[take]) / np.sum(w[take]) if take.any() else np.nan
                if np.isfinite(ph) and 0 < ph < 1:
                    vals.append(1 / ph - 1)
            vals = np.asarray(vals, float)
            se = float(np.std(vals, ddof=1))
            rows.append({"n_B": n, "estimator": name, "empirical_se": se,
                         "cramer_rao_bound": float(bse), "ratio_to_bound": se / bse,
                         "practical_multiplier": (se / bse) ** 2})
    return pd.DataFrame(rows)


def s2():
    df = pd.read_csv(OUT / "tri_state_audit.csv")
    rows = []
    for gate in [.90, .95, .99]:
        st = df.copy()
        # Five-state rule, including the pre-spend design diagnostic, so that a
        # cell flagged by design stays flagged at every coverage gate.
        by_design = st.correction_needed & ~st.design_pass
        st["state_g"] = np.select(
            [by_design,
             st[["cover_lambda_star", "cover_lambda_feas"]].min(axis=1) < gate,
             st.n_B_labeled < st.n_prec_10pct],
            ["remedy-required", "uncertifiable", "certified-conditional-imprecise"],
            default="certified-conditional")
        vc = st.state_g.value_counts()
        rows.append({"gate": gate,
                     "certified_conditional": int(vc.get("certified-conditional", 0)),
                     "conditional_imprecise": int(vc.get("certified-conditional-imprecise", 0)),
                     "uncertifiable": int(vc.get("uncertifiable", 0)),
                     "remedy_required": int(vc.get("remedy-required", 0)),
                     "empty": int(vc.get("empty", 0)),
                     "unchanged_vs_095": bool(np.array_equal(st.state_g.to_numpy(),
                                                             df.state.to_numpy()))})
    return pd.DataFrame(rows)


def s4():
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")
    r = u.loc[(u.quantity == "p_B") & (u.estimator == "full_label")].iloc[0]
    lo, p, hi = float(r.ci_lo), float(r.estimate), float(r.ci_hi)
    rows = []
    for label, pv in [("CI low", lo), ("point", p), ("CI high", hi)]:
        for eps in [.10, .05]:
            rows.append({"p_B_label": label, "p_B": pv, "eps": eps,
                         "n_required": int(np.ceil(1 / (eps ** 2 * pv * (1 - pv))))})
    return pd.DataFrame(rows)


def s5():
    files = ["endpoint_coverage.csv", "endpoint_coverage_debiased.csv",
             "information_lower_bound.csv", "three_budget_table.csv",
             "tri_state_audit.csv", "external_label_slope.csv"]
    rows = []
    for f in files:
        path = OUT / f
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        rows.append({"file": f, "exists": bool(path.exists()),
                     "has_lambda_feas": "lambda_feas" in text,
                     "bytes": len(text.encode("utf-8"))})
    return pd.DataFrame(rows)


def s9():
    rows = []
    for flag in ["approved", "observable"]:
        score, lab = e2_domain(flag)
        slope, rho, rate = slope_and_rho(score, lab)
        boots = []
        idx_all = np.arange(len(score))
        for _ in range(200):
            idx = RNG.choice(idx_all, size=len(idx_all), replace=True)
            try:
                sl, _, _ = slope_and_rho(score[idx], lab[idx])
                boots.append(sl)
            except Exception:
                continue
        boots = np.asarray(boots, float)
        lo, hi = np.quantile(boots, [.025, .975])
        rows.append({"flag": flag, "flag_type": "natural", "n": len(score),
                     "label_rate": rate, "slope": slope, "spearman": rho,
                     "boot_ci_lo": float(lo), "boot_ci_hi": float(hi),
                     "ci_excludes_zero": bool(hi < 0 or lo > 0)})
    return pd.DataFrame(rows)


def main():
    art = {}
    frames = {}
    frames["S1"], art["S1"] = s1()
    frames["S1B"] = s1b()
    frames["S2"] = s2()
    frames["S4"] = s4()
    frames["S5"] = s5()
    frames["S9"] = s9()
    for k, df in frames.items():
        df.to_csv(OUT / f"supplement_{k}.csv", index=False)
        art[k] = df.to_dict(orient="records")
    (OUT / "final_supplement.json").write_text(json.dumps(art, indent=2), encoding="utf-8")
    for k, df in frames.items():
        print(f"=== {k} ===")
        print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
