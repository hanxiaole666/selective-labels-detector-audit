#!/usr/bin/env python3
"""One-command acceptance test for the final manuscript package.

Usage:
  C:/Users/apple/anaconda3/python.exe run_tests.py

Runs every authoritative experiment, then checks that every number used in the
manuscript is reproduced from the result files. Exits non-zero on any failure.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PY = sys.executable
SCRIPTS = [
    "experiments/unified_label_mask_audit.py",
    "experiments/information_lower_bound.py",
    "experiments/endpoint_coverage_debiased.py",
    "experiments/tri_state_audit.py",
    "experiments/external_label_slope.py",
    "experiments/final_supplement.py",
    "experiments/debias_evidence.py",
    "experiments/optimal_allocation.py",
    "experiments/within_band_variation.py",
    "experiments/random_band_purchase.py",
    "experiments/smoothness_borrow.py",
    "experiments/diagnostic_confusion.py",
    "experiments/certification_frontier.py",
    "experiments/bandwidth_sweep.py",
    "experiments/screen_operating.py",
    "experiments/allocation_arm.py",
    "experiments/declared_gap_tier.py",
    "experiments/population_feasibility.py",
    "experiments/cost_ratio_gap.py",
    "experiments/engineered_hiding.py",
    "experiments/budget_interval.py",
]
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def run() -> None:
    for s in SCRIPTS:
        p = subprocess.run([PY, str(ROOT / s)], cwd=ROOT, capture_output=True, text=True)
        check(f"run {s}", p.returncode == 0, (p.stderr or p.stdout)[-300:] if p.returncode else "")

    v = subprocess.run([PY, str(ROOT / "verify_consistency.py")], cwd=ROOT,
                       capture_output=True, text=True)
    check("verify_consistency 122 checks", "ALL 122 CHECKS PASSED" in (v.stdout + v.stderr),
          (v.stdout + v.stderr)[-200:])

    ilb = pd.read_csv(RESULTS / "information_lower_bound.csv")
    check("Prop7 5% budget = 3907", int(ilb.loc[ilb.relative_error_eps == .05, "n_B_required_correct"].iloc[0]) == 3907)
    check("Prop7 10% budget = 977", int(ilb.loc[ilb.relative_error_eps == .10, "n_B_required_correct"].iloc[0]) == 977)
    bud = pd.read_csv(RESULTS / "three_budget_table.csv")
    bz = bud[bud.z == 2.8].set_index("budget")["n_B"]
    check("Prop6 existence budget computed (70)", int(bz["existence (Prop 6)"]) == 70, str(bz.to_dict()))
    check("Prop6 location budget computed (1929)", int(bz["location, decision-type (Prop 6)"]) == 1929, str(bz.to_dict()))

    deb = pd.read_csv(RESULTS / "endpoint_coverage_debiased.csv").set_index("estimator")
    check("approved raw coverage zero", deb.loc["approved_mask", "raw_cover_lambda_star"] == 0)
    check("approved debiased coverage zero", deb.loc["approved_mask", "debiased_cover_lambda_star"] == 0)
    check("full-label debiased coverage one", deb.loc["full_label", "debiased_cover_lambda_feas"] == 1)

    tri = pd.read_csv(RESULTS / "tri_state_audit.csv").set_index("config")
    check("E2 full certified-conditional-imprecise",
          tri.loc["full_label", "state"] == "certified-conditional-imprecise")
    check("E2 approved remedy-required", tri.loc["approved_mask", "state"] == "remedy-required")
    check("E2 IPS remedy-required", tri.loc["ips_full_clip5", "state"] == "remedy-required")
    check("E2 approved flagged before coverage (ESS<175)",
          tri.loc["approved_mask", "ess_full_feature"] < 175)
    check("screen is informational for UCI",
          set(tri.loc[tri.domain == "UCI", "state"]) == {"certified-conditional-imprecise"})
    check("UCI reversal removed",
          set(tri.loc[tri.domain == "UCI", "state"]) == {"certified-conditional-imprecise"})
    check("UCI approval slopes monotone", bool((tri.loc["approval@0.94", "pi_slope"] <
                                                 tri.loc["approval@0.70", "pi_slope"] <
                                                 tri.loc["approval@0.50", "pi_slope"])))
    ev = pd.read_csv(RESULTS / "debias_evidence.csv")
    check("debiasing changes at least one coverage cell", bool((ev.raw_cover_star != ev.debiased_cover_star).any()))
    opt = json.loads((RESULTS / "optimal_allocation.json").read_text(encoding="utf-8"))
    check("Prop8 optimal ratio ~1.72", abs(opt["optimal_n_B_over_n_top"] - 1.7175) < 0.01)
    check("Prop8 masked ratio ~2.69", abs(opt["optimal_ratio_masked"] - 2.691) < 0.01)
    check("Prop8 mask factor kappa ~1.57", abs(opt["kappa_masked_over_full"] - 1.567) < 0.01, str(opt["kappa_masked_over_full"]))
    check("Prop8 actual ratio ~0.13", abs(opt["actual_n_B_over_n_top"] - 0.13) < 0.01)
    conv = pd.read_csv(RESULTS / "supplement_S1B.csv")
    sm = conv[conv.estimator == "sample_mean"].set_index("n_B")
    check("CR bound convergence", bool(sm.loc[5000, "ratio_to_bound"] < sm.loc[190, "ratio_to_bound"]))
    wb = pd.read_csv(RESULTS / "within_band_variation.csv").set_index("arm")
    check("within-band score-only preserves coverage", wb.loc["score_only", "cover_star_raw"] == 1.0)
    check("within-band variation destroys coverage", wb.loc["within_delta_4", "cover_star_raw"] == 0.0)
    check("within-band SD increases", bool((wb.loc["within_delta_8", "within_band_sd_pi"] >
                                               wb.loc["within_delta_1", "within_band_sd_pi"])))

    tol = json.loads((RESULTS / "within_band_variation.json").read_text(encoding="utf-8"))["tolerance"]
    check("tolerance constant c* in (0.03, 0.06)", 0.03 < tol["c_star"] < 0.06, str(tol["c_star"]))
    dl = wb.reset_index()
    dl = dl[dl.arm.str.startswith("within_delta_")].sort_values("delta_within").set_index("arm")
    check("bias monotone in within-band delta",
          bool(dl.p_B_rel_bias_pct.is_monotonic_increasing), str(dl.p_B_rel_bias_pct.round(2).tolist()))
    rp = pd.read_csv(RESULTS / "random_band_purchase.csv").set_index(["domain", "scheme"])
    check("random purchase unbiased on real band",
          abs(rp.loc[("E2", "random"), "p_B_rel_bias_pct"]) < 2)
    check("approval acquisition biased on real band",
          rp.loc[("E2", "status_quo"), "p_B_rel_bias_pct"] < -50)
    check("random purchase covers at budget",
          rp.loc[("E2-sim", "random"), "coverage_lambda_feas"] > 0.94)
    check("approval acquisition fails at budget",
          rp.loc[("E2-sim", "status_quo"), "coverage_lambda_feas"] == 0)
    check("random purchase reaches certified-conditional",
          rp.loc[("E2-sim", "random"), "state"] == "certified-conditional")
    check("same budget both ways",
          abs(rp.loc[("E2-sim", "random"), "n_labels"] / rp.loc[("E2-sim", "status_quo"), "n_labels"] - 1) < 0.05)

    sb = pd.read_csv(RESULTS / "smoothness_borrow.csv")
    e2 = sb[sb.domain == "E2"].set_index("window")
    uc = sb[sb.domain == "UCI"].set_index("window")
    check("smoothness floor reproduced at the band window",
          abs(e2.loc[0.02, "efficiency_multiplier"] - 1.02) < 0.05, str(e2.loc[0.02, "efficiency_multiplier"]))
    check("E2 wide window is outside the bias allowance",
          abs(e2.loc[0.04, "bias_pct"]) > 5, str(e2.loc[0.04, "bias_pct"]))
    check("UCI 4% window is admissible and buys ~2x",
          abs(uc.loc[0.04, "bias_pct"]) < 5 and uc.loc[0.04, "efficiency_multiplier"] > 1.8)

    cf = json.loads((RESULTS / "diagnostic_confusion.json").read_text(encoding="utf-8"))
    check("diagnostic sensitivity 0.50", abs(cf["confusion"]["sensitivity"] - 0.5) < 0.02)
    check("diagnostic specificity 0.92", abs(cf["confusion"]["specificity"] - 0.923) < 0.02)
    check("shift criterion nearly inert", cf["shift_rule_alone_tp"] <= 1, str(cf["shift_rule_alone_tp"]))
    check("diagnostic covers 21 configurations", cf["n_configs"] == 21)

    fr = pd.read_csv(RESULTS / "certification_frontier.csv").set_index("domain")
    check("frontier E2 22.7pct", abs(fr.loc["E2 boundary band", "eps_star_pct"] - 22.673) < 0.1)
    check("frontier UCI reaches 20pct", bool(fr.loc["UCI boundary band", "reaches_20pct"]))
    check("no domain reaches 5pct", not bool(fr.reaches_5pct.any()))

    dt = pd.read_csv(RESULTS / "decision_tier.csv").set_index("domain")
    check("E2 decision power 0.68", abs(dt.loc["E2", "power_at_available"] - 0.682) < 0.02)
    check("no domain reaches 10pct reporting", not bool(dt.report_10pct_reachable.any()))
    pp = pd.read_csv(RESULTS / "decision_power_points.csv").set_index("domain")
    check("E2 80pct-power decision budget 254", int(pp.loc["E2", "n_for_power_80"]) == 254)
    check("E2 is 64 labels short of 80pct decision tier",
          int(pp.loc["E2", "n_for_power_80"]) - int(pp.loc["E2", "n_B_available"]) == 64)
    check("UCI clears 80pct-power decision tier",
          int(pp.loc["UCI", "n_for_power_80"]) <= int(pp.loc["UCI", "n_B_available"]))
    dg = pd.read_csv(RESULTS / "declared_gap_tier.csv")
    check("declared gap is monotone in g_min",
          bool(dg[dg.g_min_over_lambda == 0.2].n_B_required.mean() >
               dg[dg.g_min_over_lambda == 0.5].n_B_required.mean()))
    er = json.loads((RESULTS / "certificate_error_rates.json").read_text(encoding="utf-8"))
    check("invalid-certificate rate 0.25", abs(er["p_invalid_given_certificate"] - 0.25) < 0.01)
    check("screen NPV 0.75 PPV 0.80",
          abs(er["npv"] - 0.75) < 0.01 and abs(er["ppv"] - 0.80) < 0.01)

    bw = pd.read_csv(RESULTS / "bandwidth_sweep.csv")
    e2b = bw[bw.domain == "E2"].set_index("width")
    check("bandwidth shortfall 20.6x at 2pct", abs(e2b.loc[0.02, "shortfall_5pct"] - 20.56) < 0.1)
    check("bandwidth shortfall falls to 7.6x at 6pct", abs(e2b.loc[0.06, "shortfall_5pct"] - 7.56) < 0.1)
    check("widening drifts the estimand",
          abs(e2b.loc[0.10, "lambda_feas"] / e2b.loc[0.02, "lambda_feas"] - 1.234) < 0.02)

    so = pd.read_csv(RESULTS / "screen_operating.csv").set_index("ess_min")
    check("invalid-certificate rate 0.25 at 100", abs(so.loc[100, "p_biased_given_certificate"] - 0.25) < 0.01)
    check("invalid-certificate rate zero at 175", so.loc[175, "p_biased_given_certificate"] == 0)
    check("screen loss optimum at 175 for R>=5",
          abs(so[[f"loss_R{r}" for r in (5, 10, 25, 50, 100)]].idxmin().iloc[0] - 175) < 1)
    al = json.loads((RESULTS / "allocation_arm.json").read_text(encoding="utf-8"))
    check("Prop8 argmin 1.72 at every budget",
          set(v["argmin_ratio"] for v in al["argmin_by_budget"].values()) == {1.72})

    pf = pd.read_csv(RESULTS / "population_feasibility.csv")
    e2p = pf[(pf.domain == "E2") & (pf.eps == .05)].iloc[0]
    check("E2 5pct tier is infeasible, not underfunded", e2p.status == "infeasible")
    check("E2 5pct needs 195350 test rows", int(e2p.test_rows_needed) == 195350)
    check("E2 10pct needs 48850 test rows",
          int(pf[(pf.domain == "E2") & (pf.eps == .10)].iloc[0].test_rows_needed) == 48850)
    check("UCI clears 20pct tier", pf[(pf.domain == "UCI") & (pf.eps == .20)].iloc[0].status == "met")
    cg = json.loads((RESULTS / "cost_ratio_gap.json").read_text(encoding="utf-8"))
    m3 = [r for r in cg["mapping"] if r["cost_ratio"] == 3][0]
    check("cost ratio 3 needs 212 labels", m3["n_B_required"] == 212 and not m3["feasible"])
    m1 = [r for r in cg["mapping"] if r["cost_ratio"] == 1][0]
    check("cost ratio 1 is affordable", m1["n_B_required"] == 103 and m1["feasible"])
    d4 = [r for r in cg["detectors"] if r["detector"] == "D4 fusion"][0]
    check("D4 decision needs 242 labels", d4["n_B_required"] == 242 and not d4["feasible_at_190"])

    ws = pd.read_csv(RESULTS / "width_star.csv")
    e2w = ws[ws.domain == "E2"].set_index("eps")
    check("E2 10pct needs a 13pct band", abs(e2w.loc[0.10, "w_star"] - 0.13) < 0.006)
    check("E2 5pct needs a 42.5pct band", abs(e2w.loc[0.05, "w_star"] - 0.425) < 0.006)
    check("widening to 13pct moves the estimand >20pct",
          abs(e2w.loc[0.10, "estimand_shift_pct"]) > 20)
    cgn = ws[ws.domain == "credit-g"]
    check("credit-g cannot reach 10pct at any width",
          bool(np.isnan(cgn[cgn.eps == .10].w_star.iloc[0])))

    eh = pd.read_csv(RESULTS / "engineered_hiding.csv")
    e2r = eh[(eh.domain == "E2") & (eh.scheme == "random") & (eh.target_rate == .5)].iloc[0]
    e2o = eh[(eh.domain == "E2") & (eh.scheme == "outcome") & (eh.target_rate == .5)].iloc[0]
    check("random hiding unbiased", abs(e2r.bias_pct) < 3)
    check("outcome hiding biased by ~2/3", e2o.bias_pct < -60)
    check("random hiding covers", e2r.coverage_lambda_feas > 0.98)
    check("outcome hiding collapses coverage", e2o.coverage_lambda_feas < 0.30)
    check("same label count both ways", abs(int(e2r.kept_labels) - int(e2o.kept_labels)) <= 3)

    bi = pd.read_csv(RESULTS / "budget_interval.csv").set_index("target_eps")
    check("5pct budget interval is [2848, 5581]",
          int(bi.loc[0.05, "n_at_lower_p"]) == 5581 and int(bi.loc[0.05, "n_at_upper_p"]) == 2848)
    check("10pct budget interval is [712, 1396]",
          int(bi.loc[0.10, "n_at_lower_p"]) == 1396 and int(bi.loc[0.10, "n_at_upper_p"]) == 712)
    check("10pct infeasible at both interval ends", bool(bi.loc[0.10, "infeasible_at_both_ends"]))
    check("20pct straddles the band", not bool(bi.loc[0.20, "infeasible_at_both_ends"]))
    pl = pd.read_csv(RESULTS / "pilot_planning.csv").set_index("pilot_labels")
    check("100-label pilot leaves a 2.5x planning range",
          abs(pl.loc[100, "budget_ratio_5pct"] - 2.499) < 0.02)

    slope = pd.read_csv(RESULTS / "external_label_slope.csv")
    check("two natural E2 flag channels", int((slope.flag_type == "natural").sum()) == 2)
    check("simulated rows explicitly labelled", int((slope.flag_type == "simulated").sum()) == 2)

    s1 = pd.read_csv(RESULTS / "supplement_S1.csv")
    check("Monte Carlo CR bound holds", bool(s1.bound_holds.all()))
    s2 = pd.read_csv(RESULTS / "supplement_S2.csv")
    check("gate threshold stability", bool(s2.unchanged_vs_095.all()))
    s4 = pd.read_csv(RESULTS / "supplement_S4.csv").set_index(["p_B_label", "eps"])
    check("p_B sensitivity point 5%", int(s4.loc[("point", .05), "n_required"]) == 3907)

    pdf = ROOT / "main_v30.pdf"
    check("final PDF compiled", pdf.exists() and pdf.stat().st_size > 100_000,
          f"{pdf.stat().st_size if pdf.exists() else 0} bytes")
    # Stale-PDF guard: the delivered PDF must be built from the current sources.
    sources = [p for p in (ROOT / "main.tex", ROOT / "appendix_tables.tex", ROOT / "appendix_text.tex")
               if p.exists()]
    newest_source = max(p.stat().st_mtime for p in sources)
    pdf_fresh = pdf.exists() and pdf.stat().st_mtime >= newest_source
    check("PDF is not older than sources", bool(pdf_fresh),
          f"pdf={pdf.stat().st_mtime if pdf.exists() else 0} newest_source={newest_source}")
    bib_count = (ROOT / "main.tex").read_text(encoding="utf-8").count("\\bibitem{")
    check("bibliography has 28 entries", bib_count == 28, str(bib_count))
    print("\n" + ("ALL TESTS PASSED" if not FAILURES else f"FAILURES: {FAILURES}"))
    if FAILURES:
        sys.exit(1)


if __name__ == "__main__":
    run()
