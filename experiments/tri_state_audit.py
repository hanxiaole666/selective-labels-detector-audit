#!/usr/bin/env python3
"""B1/X2: five-state audit decision, with an ex ante identification diagnostic.

States, in order of precedence:
  empty                       certificate is empty
  remedy-required             the certificate relies on an inverse-propensity
                              correction, and that correction fails the design
                              diagnostic (ESS of full-feature weights below the
                              loss-asymmetric threshold, or a full-feature /
                              score-only disagreement above 50%). The remedy is
                              to re-buy the band at random (Proposition 9), not
                              to abandon the audit. This is a pre-spend test: it
                              does not use the outcome labels of the unlabelled
                              cases.
  uncertifiable               debiased endpoint coverage < 0.95
  certified-conditional-imprecise  gate passes, n_B < n_prec(eps)
  certified-conditional            gate passes, n_B >= n_prec(eps)

The state names carry "conditional" because any certificate issued to a
corrected estimator is conditional on the ignorability of label availability
given the covariates in the correction.

UCI cells are checked with the same diagnostic but do not depend on a
correction, so a failed diagnostic there would only be informational.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
PARENT = ROOT.parent
sys.path.insert(0, str(PARENT / "experiments"))
from run_realdata_validation import (  # noqa: E402
    build_features, fit_logistic, load_split, predict_logistic,
)

OUT = ROOT / "results"
CFG = {"standardize": True, "iterations": 8, "l2": 1e-4}
B = 500
SEED = 42
EPS = 0.10
ESS_MIN = 175.0   # loss-asymmetric operating point, see screen_operating.py
SHIFT_MAX = 0.50
CORRECTED = {"approved_mask", "ips_score", "ips_full_clip5"}


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def jensen(p, n):
    if not np.isfinite(p) or p <= 0 or p >= 1 or n < 2:
        return np.nan
    return float(1 / p - (p * (1 - p) / n) / p ** 3 - 1)


def n_prec(p, eps=EPS):
    return 1 / (eps ** 2 * p * (1 - p)) if 0 < p < 1 else np.inf


def ess(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / np.sum(w ** 2)) if w.size and np.sum(w ** 2) > 0 else 0.0


def hajek(y, w):
    return float(np.sum(y * w) / np.sum(w)) if np.sum(w) > 0 else np.nan


def decide(cover_t, cover_b, nonempty, n_b, p_b, design_ok, applies):
    if not nonempty:
        return "empty"
    if applies and not design_ok:
        # The screen withholds the certificate and routes the acquisition to the
        # random-purchase remedy of Proposition 9; it does not declare the
        # configuration dead, because the remedy costs one sample and is exact.
        return "remedy-required"
    if min(cover_t, cover_b) < 0.95:
        return "uncertifiable"
    if n_b < n_prec(p_b):
        return "certified-conditional-imprecise"
    return "certified-conditional"


def slope(score, lab):
    s = (score - score.mean()) / (score.std() + 1e-12)
    return float(LogisticRegression(max_iter=5000).fit(s.reshape(-1, 1), lab.astype(int)).coef_[0, 0])


def design_diagnostic(y, lab, band, pi_score, pi_full):
    """Ex ante check: can the correction be trusted inside the band?"""
    take = band & lab
    if not take.any():
        return {"ess_full_feature": 0.0, "p_B_full_feature": np.nan,
                "p_B_score_only": np.nan, "rel_shift": np.nan,
                "design_pass": False, "design_reason": "no labelled band rows"}
    wf = 1 / np.clip(pi_full[take], 1e-6, 1)
    ws = 1 / np.clip(pi_score[take], 1e-6, 1)
    pb_ff = hajek(y[take], wf)
    pb_sc = hajek(y[take], ws)
    shift = abs(pb_ff - pb_sc) / pb_sc if pb_sc and np.isfinite(pb_sc) else np.nan
    e = ess(wf)
    ok = bool(e >= ESS_MIN and (not np.isfinite(shift) or shift <= SHIFT_MAX))
    reasons = []
    if e < ESS_MIN:
        reasons.append(f"ESS={e:.0f}<{ESS_MIN:.0f}")
    if np.isfinite(shift) and shift > SHIFT_MAX:
        reasons.append(f"shift={shift:.2f}>{SHIFT_MAX:.2f}")
    return {"ess_full_feature": e, "p_B_full_feature": pb_ff, "p_B_score_only": pb_sc,
            "rel_shift": shift, "design_pass": ok,
            "design_reason": "; ".join(reasons) if reasons else "passes"}


def e2_states():
    df = pd.read_csv(OUT / "endpoint_coverage_debiased.csv")
    u = pd.read_csv(OUT / "unified_label_mask_audit.csv")

    tr = load_split(PARENT / "data" / "raw" / "bureau_e2_train.parquet")
    te = load_split(PARENT / "data" / "raw" / "bureau_e2_test.parquet")
    Xtr, cols, fill = build_features(tr)
    Xte, _, _ = build_features(te, feature_cols=cols, fill_values=fill)
    yte = te.y_true.to_numpy(int)
    ytr = tr.y_true.to_numpy(int)
    app_tr, app_te = tr.approved.to_numpy(bool), te.approved.to_numpy(bool)
    n = len(yte)
    sm = fit_logistic(Xtr[app_tr], ytr[app_tr], CFG)
    score = np.asarray(predict_logistic(sm, Xte))
    order = np.argsort(-score)
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True

    s_tr = np.asarray(predict_logistic(sm, Xtr)).reshape(-1, 1)
    pi_score = np.clip(LogisticRegression(max_iter=1000).fit(s_tr, app_tr)
                       .predict_proba(score.reshape(-1, 1))[:, 1], .01, .99)
    pi_full = np.zeros(n)
    for it, iv in KFold(5, shuffle=True, random_state=42).split(Xtr):
        m = LogisticRegression(max_iter=1000).fit(Xtr[it], app_tr[it])
        pi_full += m.predict_proba(Xte)[:, 1] / 5
    lo, hi = np.quantile(pi_full, [.05, .95])
    pi_full = np.clip(pi_full, lo, hi)

    masks = {"approved_mask": app_te, "ips_score": app_te,
             "ips_full_clip5": app_te, "observable_mask": te.observable.to_numpy(bool),
             "full_label": np.ones(n, bool)}
    map_name = {"full_label": "full_label", "approved_mask": "approved_mask",
                "observable_mask": "observable_mask", "ips_score": "ips_score_pi",
                "ips_full_clip5": "ips_full_cv_clip5"}
    rows = []
    for _, r in df.iterrows():
        cover_t = float(r.debiased_cover_lambda_star)
        cover_b = float(r.debiased_cover_lambda_feas)
        lo_, hi_ = float(r.debiased_certificate_lo), float(r.debiased_certificate_hi)
        key = map_name[r.estimator]
        pb = float(u.loc[(u.quantity == "p_B") & (u.estimator == key), "estimate"].iloc[0])
        n_b = int(u.loc[(u.quantity == "p_B") & (u.estimator == key), "n_labeled"].iloc[0])
        applies = r.estimator in CORRECTED
        if r.estimator == "full_label":
            diag = {"ess_full_feature": np.nan, "rel_shift": np.nan, "design_pass": True,
                    "design_reason": "not applicable: labels are the outcome field"}
        else:
            diag = design_diagnostic(yte, masks[r.estimator], band, pi_score, pi_full)
        rows.append({"domain": "E2", "config": r.estimator, "source": r.estimator,
                     "rate": np.nan, "achieved_rate": np.nan, "pi_slope": np.nan,
                     "n_B_labeled": n_b, "p_B_est": pb, "n_prec_10pct": n_prec(pb),
                     "cover_lambda_star": cover_t, "cover_lambda_feas": cover_b,
                     "certificate_lo": lo_, "certificate_hi": hi_, "corrected_width": hi_ - lo_,
                     "correction_needed": applies,
                     "ess_full_feature": diag["ess_full_feature"],
                     "rel_shift_ff_vs_score": diag["rel_shift"],
                     "design_pass": diag["design_pass"], "design_reason": diag["design_reason"],
                     "state": decide(cover_t, cover_b, lo_ < hi_, n_b, pb,
                                     diag["design_pass"], applies)})
    return rows


def uci_states(boot_idx):
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.4, random_state=SEED, stratify=y)
    m = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    score = m.predict_proba(Xte)[:, 1]
    n = len(yte)
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    truth_t, truth_b = endpoint(yte[top].mean()), endpoint(yte[band].mean())
    u = np.random.default_rng(SEED).random(n)
    base = np.exp(-2.5 * score)
    rows = []
    for source in ["outcome", "approval"]:
        for rate in [0.94, 0.70, 0.50]:
            p = np.full(n, rate) if source == "outcome" else np.clip(rate * base / base.mean(), 0, 1)
            lab = u < p
            achieved = float(lab.mean())
            sl = slope(score, lab)
            pb = float(yte[band & lab].mean())
            # Informational diagnostic: full-feature propensity of the mask.
            pi_ff = np.clip(LogisticRegression(max_iter=3000).fit(Xte, lab.astype(int))
                            .predict_proba(Xte)[:, 1], .01, .99)
            s_std = (score - score.mean()) / (score.std() + 1e-12)
            pi_sc = np.clip(LogisticRegression(max_iter=3000).fit(s_std.reshape(-1, 1), lab.astype(int))
                            .predict_proba(s_std.reshape(-1, 1))[:, 1], .01, .99)
            diag = design_diagnostic(yte, lab, band, pi_sc, pi_ff)
            ts, bs = [], []
            for idx in boot_idx:
                yys, lls = yte[idx], lab[idx]
                t, b = top[idx], band[idx]
                pt = yys[t & lls].mean() if (t & lls).any() else np.nan
                pbt = yys[b & lls].mean() if (b & lls).any() else np.nan
                ts.append(jensen(pt, int((t & lls).sum())))
                bs.append(jensen(pbt, int((b & lls).sum())))
            t, b = np.asarray(ts, float), np.asarray(bs, float)
            ok = np.isfinite(t) & np.isfinite(b)
            t, b = t[ok], b[ok]
            tlo, thi = np.quantile(t, [.025, .975])
            blo, bhi = np.quantile(b, [.025, .975])
            ct = float(np.mean((tlo <= truth_t) & (truth_t <= thi)))
            cb = float(np.mean((blo <= truth_b) & (truth_b <= bhi)))
            lo_, hi_ = float(thi), float(blo)
            rows.append({"domain": "UCI", "config": f"{source}@{rate:.2f}", "source": source,
                         "rate": rate, "achieved_rate": achieved, "pi_slope": sl,
                         "n_B_labeled": int((band & lab).sum()), "p_B_est": pb,
                         "n_prec_10pct": n_prec(pb),
                         "cover_lambda_star": ct, "cover_lambda_feas": cb,
                         "certificate_lo": lo_, "certificate_hi": hi_, "corrected_width": hi_ - lo_,
                         "correction_needed": False,
                         "ess_full_feature": diag["ess_full_feature"],
                         "rel_shift_ff_vs_score": diag["rel_shift"],
                         "design_pass": diag["design_pass"], "design_reason": diag["design_reason"],
                         "state": decide(ct, cb, lo_ < hi_, int((band & lab).sum()), pb,
                                         diag["design_pass"], False)})
    return rows


def main():
    rng = np.random.default_rng(20261208)
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    n_test = int(len(data) * .4)
    boot_idx = [rng.integers(0, n_test, n_test) for _ in range(B)]
    rows = e2_states() + uci_states(boot_idx)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tri_state_audit.csv", index=False)
    rule = ("empty; else if the certificate needs a propensity correction and that correction fails "
            f"the design diagnostic (ESS<{ESS_MIN:.0f} or relative shift>{SHIFT_MAX:.2f}), "
            "remedy-required; else coverage<0.95 uncertifiable; else n_B<n_prec(10%) "
            "certified-conditional-imprecise; else certified-conditional")
    (OUT / "tri_state_audit.json").write_text(
        json.dumps({"rule": rule, "B": B, "eps": EPS, "ess_min": ESS_MIN, "shift_max": SHIFT_MAX,
                    "rows": df.to_dict(orient="records")}, indent=2), encoding="utf-8")
    cols = ["domain", "config", "achieved_rate", "pi_slope", "n_B_labeled", "cover_lambda_star",
            "cover_lambda_feas", "ess_full_feature", "rel_shift_ff_vs_score", "state"]
    print(df[cols].round(3).to_string(index=False))
    print("\nstate counts:\n", df.state.value_counts().to_string())


if __name__ == "__main__":
    main()
