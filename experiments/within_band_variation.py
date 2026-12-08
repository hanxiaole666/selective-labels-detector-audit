#!/usr/bin/env python3
"""B2/X2: controlled within-band variation, delta sweep and tolerance constant.

We hold the UCI score fixed and change only the label-generating variable:

  score_only    label probability depends on the score only
  delta_*       label probability depends on a covariate residualised on score
                within the boundary band, strength delta
  mixed         score term plus within-band term

Two readings are reported per arm:
  * coverage of the feasible endpoint (saturates at 0/1, so it cannot rank arms)
  * relative bias of the estimated band label rate p_B against the full-label
    band rate, which is monotone in delta

The tolerance constant c* is the within-band coefficient of variation of the
label propensity at which the relative bias of p_B reaches 10%. Below c* the
Proposition 7 budget is a sufficient precision statement; above it no budget
fixes the bias.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEED = 42
B = 300
R = 400          # independent label draws used to separate systematic bias from sampling noise
RATE = 0.70
EPS = 0.10
BIAS_LIMIT = 0.10  # |relative bias of p_B| that we are willing to call tolerable

DELTAS = [0.002, 0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 4.0, 8.0]


def endpoint(p):
    return 1 / p - 1 if 0 < p < 1 else np.nan


def jensen(p, n):
    if not np.isfinite(p) or p <= 0 or p >= 1 or n < 2:
        return np.nan
    return float(1 / p - (p * (1 - p) / n) / p ** 3 - 1)


def n_prec(p, eps=EPS):
    return 1 / (eps ** 2 * p * (1 - p)) if 0 < p < 1 else np.inf


def calibrate(eta, target):
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(eta + mid)))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def slope_logit(score, p):
    s = (score - score.mean()) / (score.std() + 1e-12)
    y = np.log(p / (1 - p))
    return float(np.polyfit(s, y, 1)[0])


def arm_name(delta: float) -> str:
    if delta == 0:
        return "score_only"
    return "within_delta_" + f"{delta:g}".replace(".", "p")


def tolerance_constant(df: pd.DataFrame) -> dict:
    """Smallest within-band CV of pi at which |bias| exceeds BIAS_LIMIT."""
    d = df[df.arm != "mixed"].sort_values("within_band_cv_pi").reset_index(drop=True)
    d["abs_bias"] = d.p_B_rel_bias_pct.abs() / 100
    hit = d[d.abs_bias >= BIAS_LIMIT]
    if hit.empty:
        return {"c_star": None, "note": "no arm exceeds the bias limit"}
    first = hit.index[0]
    if first == 0:
        return {"c_star": float(d.loc[0, "within_band_cv_pi"]),
                "note": "bias limit already exceeded at the smallest CV"}
    prev = d.loc[first - 1]
    cur = d.loc[first]
    x0, x1 = prev.within_band_cv_pi, cur.within_band_cv_pi
    y0, y1 = prev.abs_bias, cur.abs_bias
    c_star = x0 + (BIAS_LIMIT - y0) * (x1 - x0) / (y1 - y0) if y1 > y0 else x1
    return {"c_star": float(c_star), "bracketed_by": [float(x0), float(x1)],
            "bias_at_bracket": [float(y0) * 100, float(y1) * 100],
            "note": "linear interpolation of the crossing between adjacent arms"}


def main():
    data = pd.read_csv(ROOT / "data" / "uci_credit.csv")
    ycol = "default payment next month"
    y = data[ycol].to_numpy(int)
    X = data.drop(columns=[ycol, "ID"]).to_numpy(float)
    all_idx = np.arange(len(data))
    Xtr, Xte, ytr, yte, _, ite = train_test_split(
        X, y, all_idx, test_size=.4, random_state=SEED, stratify=y)
    m = LogisticRegression(max_iter=5000).fit(Xtr, ytr)
    score = m.predict_proba(Xte)[:, 1]
    n = len(yte)
    order = np.argsort(-score)
    top = np.zeros(n, bool); top[order[:int(.15 * n)]] = True
    band = np.zeros(n, bool); band[order[int(.29 * n):int(.31 * n)]] = True
    truth_t, truth_b = endpoint(yte[top].mean()), endpoint(yte[band].mean())
    band_rate_true = float(yte[band].mean())

    rng = np.random.default_rng(SEED)
    u = rng.random(n)
    u_rep = rng.random((R, n))
    boot = [rng.integers(0, n, n) for _ in range(B)]
    s_std = (score - score.mean()) / (score.std() + 1e-12)
    y_res = yte - (np.polyval(np.polyfit(score[band], yte[band], 1), score))
    y_res = (y_res - y_res.mean()) / (y_res.std() + 1e-12)
    noise = rng.normal(size=n)
    arms = [("score_only", -1.0, 0.0, 0.0)]
    arms += [(arm_name(d), 0.0, d, 1.0) for d in DELTAS]
    arms += [("mixed", -1.0, 4.0, 1.0)]
    rows = []
    for name, gamma, delta, rho in arms:
        z = rho * y_res + np.sqrt(max(0.0, 1 - rho ** 2)) * noise
        A = np.vstack([np.ones(band.sum()), score[band]]).T
        coef, *_ = np.linalg.lstsq(A, z[band], rcond=None)
        z_res = z - (coef[0] + coef[1] * score)
        z_res = (z_res - z_res.mean()) / (z_res.std() + 1e-12)
        eta = gamma * s_std + delta * z_res
        c = calibrate(eta, RATE)
        p = 1 / (1 + np.exp(-(eta + c)))
        lab = u < p
        pb = float(yte[band & lab].mean())
        nb = int((band & lab).sum())
        # Systematic bias: average p_B over R independent label draws. A single
        # draw has a standard error of roughly 15% at n_B ~ 240, which would
        # otherwise swamp the effect we are trying to measure.
        rep = []
        for _ in range(R):
            lab_r = u_rep[_] < p
            rep.append(float(yte[band & lab_r].mean()))
        pb_mean = float(np.mean(rep))
        rt, dt = [], []
        rf, df = [], []
        rt_e, rf_e = [], []
        pi_est = LogisticRegression(max_iter=5000).fit(s_std.reshape(-1, 1), lab.astype(int)).predict_proba(s_std.reshape(-1, 1))[:, 1]
        pi_est = np.clip(pi_est, .01, .99)
        for idx in boot:
            ys, ls, ts, bs = yte[idx], lab[idx], top[idx], band[idx]
            pt = ys[ts & ls].mean() if (ts & ls).any() else np.nan
            pbf = ys[bs & ls].mean() if (bs & ls).any() else np.nan
            wt = 1 / np.clip(p[idx], 1e-6, 1)[ts & ls]
            wb = 1 / np.clip(p[idx], 1e-6, 1)[bs & ls]
            pt_h = np.sum(ys[ts & ls] * wt) / np.sum(wt) if (ts & ls).any() else np.nan
            pb_h = np.sum(ys[bs & ls] * wb) / np.sum(wb) if (bs & ls).any() else np.nan
            wt_e = 1 / pi_est[idx][ts & ls]
            wb_e = 1 / pi_est[idx][bs & ls]
            pt_e = np.sum(ys[ts & ls] * wt_e) / np.sum(wt_e) if (ts & ls).any() else np.nan
            pb_e = np.sum(ys[bs & ls] * wb_e) / np.sum(wb_e) if (bs & ls).any() else np.nan
            rt.append(endpoint(pt)); rf.append(endpoint(pbf))
            dt.append(jensen(pt_h, int((ts & ls).sum())))
            df.append(jensen(pb_h, int((bs & ls).sum())))
            rt_e.append(endpoint(pt_e)); rf_e.append(endpoint(pb_e))
        def cov(vals, truth):
            v = np.asarray(vals, float); v = v[np.isfinite(v)]
            if len(v) == 0:
                return np.nan
            lo, hi = np.quantile(v, [.025, .975])
            return float(np.mean((lo <= truth) & (truth <= hi)))
        rows.append({"arm": name, "gamma_score": gamma, "delta_within": delta, "rho": rho,
                     "achieved_rate": float(lab.mean()),
                     "pi_slope_vs_score": slope_logit(score, p),
                     "within_band_sd_pi": float(np.std(p[band], ddof=1)),
                     "within_band_mean_pi": float(np.mean(p[band])),
                     "within_band_cv_pi": float(np.std(p[band], ddof=1) / np.mean(p[band])),
                     "n_B": nb, "p_B_est": pb, "p_B_mean_reps": pb_mean,
                     "p_B_true_full_label": band_rate_true,
                     "p_B_rel_bias_pct": float((pb_mean - band_rate_true) / band_rate_true * 100),
                     "p_B_single_draw_bias_pct": float((pb - band_rate_true) / band_rate_true * 100),
                     "lambda_feas_rel_bias_pct": float(
                         (endpoint(pb_mean) - truth_b) / truth_b * 100) if 0 < pb_mean < 1 else np.nan,
                     "attainable_eps": float(1 / np.sqrt(nb * pb * (1 - pb))),
                     "n_prec_10pct": n_prec(pb),
                     "cover_star_raw": cov(rt, truth_t),
                     "cover_feas_raw": cov(rf, truth_b),
                     "cover_star_debiased": cov(dt, truth_t),
                     "cover_feas_debiased": cov(df, truth_b),
                     "cover_star_debiased_est": cov(rt_e, truth_t),
                     "cover_feas_debiased_est": cov(rf_e, truth_b)})
    out = pd.DataFrame(rows)
    out["state"] = np.where(
        out[["cover_star_debiased_est", "cover_feas_debiased_est"]].min(axis=1) < .95,
        "uncertifiable", "certified-conditional-imprecise")
    out.to_csv(OUT / "within_band_variation.csv", index=False)

    tol = tolerance_constant(out)
    sweep = out[out.arm != "mixed"].sort_values("within_band_cv_pi")
    sweep[["arm", "delta_within", "within_band_cv_pi", "within_band_sd_pi",
           "p_B_mean_reps", "p_B_rel_bias_pct", "cover_feas_raw",
           "cover_feas_debiased_est"]].to_csv(OUT / "within_band_tolerance.csv", index=False)

    (OUT / "within_band_variation.json").write_text(
        json.dumps({"rate": RATE, "B": B, "eps": EPS, "bias_limit": BIAS_LIMIT,
                    "truth": {"lambda_star": truth_t, "lambda_feas": truth_b,
                              "p_B_full_label": band_rate_true},
                    "tolerance": tol, "rows": out.to_dict(orient="records")}, indent=2),
        encoding="utf-8")
    cols = ["arm", "delta_within", "within_band_cv_pi", "p_B_mean_reps", "p_B_rel_bias_pct",
            "cover_feas_raw", "cover_feas_debiased_est", "state"]
    print(out[cols].round(4).to_string(index=False))
    print("\ntolerance constant:", json.dumps(tol, indent=2))


if __name__ == "__main__":
    main()
