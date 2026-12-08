#!/usr/bin/env python3
"""Paper-to-data consistency checks for the expanded methods note."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEXT = (ROOT / "main.tex").read_text(encoding="utf-8")
checks: list[tuple[str, bool]] = []


def add(name: str, ok: bool) -> None:
    checks.append((name, bool(ok)))


tokens = [
    "0.2275", "3.40", "0.2147", "0.1189", "335.9", "335.2", "0.001",
    "0.003", "0.016", "0.177", "0.29", "0.258", "6.6", "0.132",
    "0.2277", "0.1158", "0.0063", "21.26", "4.66",
    "6.3", "80", "2.69", "0.39", "9.34", "12.16", "0.1350", "0.0455",
    "2002", "9,531", "9,489", "938", "978", "62",
    "90", "0.0200", "1,929", "0.8", "0.1416", "0.1478",
    "0.1503", "0.2285", "0.1141", "0.0895", "0.1172", "0.1137",
]
for t in tokens:
    add(f"manuscript contains {t}", t in TEXT)

keys = [
    "lakkaraju2017", "feelders1996", "crook2006", "banasik2003", "anderson2023",
    "anderson2019", "kozodoi2025", "coston2020", "ribeiro2025", "aparicio2020", "palma2026",
    "chongmankhong2026", "zhao2024", "madras2018", "mozannar2020", "feng2024calm",
    "yu2025gptlgbm", "zakariya2026", "liu2026ipm", "bottou2013", "swaminathan2015",
    "dudik2011", "li2011", "elkan2001", "saito2015", "tang2025", "creditg",
]
for k in keys:
    add(f"bibitem {k}", f"\\bibitem{{{k}}}" in TEXT)

for sec in ["Research objectives", "Dataset and sample description",
            "Baseline comparison and positioning", "Theoretical and practical implications"]:
    add(f"section {sec}", f"\\section{{{sec}}}" in TEXT)

lines = (ROOT / "HIGHLIGHTS.md").read_text(encoding="utf-8").splitlines()
highlights = [ln[2:].strip() for ln in lines if ln.startswith("- ")]
add("four highlights", len(highlights) == 4)
for i, h in enumerate(highlights, 1):
    add(f"highlight {i} within 85 characters", len(h) <= 85)
add("abstract under 200 words", len((ROOT / "ABSTRACT.txt").read_text(encoding="utf-8").strip().split()) <= 200)

for fam in ["D0 constant negative", "D1 stale", "D2 rule-first", "D3 refreshed", "D4 fusion"]:
    add(f"family {fam}", fam in TEXT)

for f in ["cost_nested_selection.csv", "phase_diagram_e2.csv", "ope_validity_map.csv",
          "power_table.csv", "cross_domain_creditg.csv", "overlap_flip_analysis.csv",
          "blind_ci.json", "ope_diagnostics.json", "cost_identified_v2.csv",
          "dgp_c_overlap_scan.csv"]:
    add(f"result file {f}", (ROOT / "results" / f).exists())

for bad in ["Xiaole Han", "hanxiaoleop", "0009-0009-9611-2368",
            "Qilu Institute", "github.com/hanxiaole666"]:
    add(f"anonymized: no {bad}", bad not in TEXT)
add("compiled PDF exists", (ROOT / "main.pdf").exists())
add("audit checklist exists", (ROOT / "AUDIT_CHECKLIST.md").exists())

extra = [
    "\\label{sec:intro}", "\\label{sec:objectives}", "\\label{sec:data}",
    "\\label{sec:cost}", "\\label{sec:baseline}", "\\label{sec:implications}",
    "\\label{tab:mapping}", "\\label{tab:nested}",
    "\\label{tab:reconcile}", "\\label{tab:protocol}", "\\label{app:proof}",
    "Corollary A", "Corollary B", "precision arbitrage", "nested selection",
    "underpowered", "validity map", "five instruments",
]
for lit in extra:
    add(f"manuscript literal {lit}", lit in TEXT)

assert len(checks) == 122, f"expected 121 checks, got {len(checks)}"
failed = [name for name, ok in checks if not ok]
if failed:
    for name in failed:
        print(f"FAIL {name}")
    raise SystemExit(f"Consistency checks: {len(checks)-len(failed)}/{len(checks)} passed")
print(f"ALL {len(checks)} CHECKS PASSED")
