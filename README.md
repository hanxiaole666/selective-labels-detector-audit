# When Are Cost Comparisons Identified?

Reproducibility package for the methods note *When Are Cost Comparisons Identified? A Caution and an Audit Protocol for Hybrid Decision Systems*.

Every substantive number in the manuscript is produced by a script in `experiments/`, stored in `results/`, and checked by `run_tests.py`. 

## Quick start

# full acceptance suite: 21 experiments + 122 consistency checks + 107 number assertions

python -W ignore verify_consistency.py
python -m pytest -q tests/test_submission.py
python run_tests.py

```

Expected: `ALL 122 CHECKS PASSED`, `8 passed`, `ALL TESTS PASSED`. 

Requirements: Python 3 with `numpy`, `pandas`, `scikit-learn`, `scipy`; TeX Live with `elsarticle`, `algorithm`, `algpseudocode`, `lineno`, `booktabs`, `graphicx`. The UCI CSV is included; the E2 parquet files come from the published benchmark and are **not redistributed**; credit-g is fetched from OpenML.


| Requirement | Status |
|---|---|
| Tables as editable text, cited in order | 37 tables, all referenced |
| Figures as separate files, cited in order | 10 PNGs in `figures/` |
| Research data / code availability statement | `DATA_PROVENANCE.md`, reproducibility section |
| Anonymized submission, identifying title page separate | no author names in `main.tex` |


## Repository layout

- `experiments/` — 21 authoritative scripts plus earlier-stage scripts; deterministic with fixed seeds.
- `results/` — CSV/JSON outputs, the single source of truth for every reported number.
- `figures/` — publication figures.
- `logs/` — append-only test and build logs.
- `verify_consistency.py` — 122 paper-to-source literal checks.
- `run_tests.py` — reruns all 21 scripts, then consistency and number checks.
- `tests/` — submission assertions and ZIP builders.

## Claim-to-code traceability

| Paper item | Program | Result file | Table / figure |
|---|---|---|---|
| Props. 1–5, Corollaries A–C | `main.tex`; symbolic derivation | — | formal-setup section |
| Break-even precision and cost grid | `experiments/cost_nested_selection.py` | `results/cost_nested_selection_summary.csv` | Table 2, fig12 |
| Unified band definition and mask audit | `experiments/unified_label_mask_audit.py` | `results/unified_label_mask_audit.csv` | Table 9 |
| Prop. 6 budgets (70 / 756 / 70 / 1,929) | `experiments/information_lower_bound.py` | `results/information_lower_bound.csv`, `results/three_budget_table.csv` | Table 4 |
| Prop. 7 floor and budget interval | `experiments/information_lower_bound.py`, `experiments/budget_interval.py` | `results/budget_interval.csv`, `results/pilot_planning.csv` | Tables 4, 24 |
| Prop. 8 allocation and its control arm | `experiments/optimal_allocation.py`, `experiments/allocation_arm.py` | `results/optimal_allocation.json`, `results/allocation_arm.json` | Tables 5, 6 |
| Prop. 9 random purchase | `experiments/random_band_purchase.py` | `results/random_band_purchase.csv` | Table 33 |
| Prop. 10 structure-dependent budget | `experiments/smoothness_borrow.py` | `results/smoothness_borrow.csv` | Table 26 |
| Prop. 11 population constraint and w\* | `experiments/population_feasibility.py` | `results/population_feasibility.csv`, `results/width_star.csv` | Tables 11, 12 |
| Declared-gap decision tier | `experiments/declared_gap_tier.py`, `experiments/cost_ratio_gap.py` | `results/decision_power_points.csv`, `results/declared_gap_tier.csv`, `results/cost_ratio_gap.csv` | Tables 23–25 |
| Five-state audit and screen operating point | `experiments/tri_state_audit.py`, `experiments/screen_operating.py`, `experiments/diagnostic_confusion.py` | `results/tri_state_audit.csv`, `results/screen_operating.csv`, `results/diagnostic_confusion.csv` | Tables 20, 28, 34 |
| Real outcomes, engineered acquisition | `experiments/engineered_hiding.py` | `results/engineered_hiding.csv` | Table 37 |

## Data provenance and limits

- **E2 bureau-to-workout**: 9,531 train / 9,489 test records; **the publisher declares the labels synthetic**. A benchmark, not observed credit outcomes.
- **UCI credit-card clients**: observed outcomes, 30,000 rows, public mirror; used for the real-outcome engineered-hiding arm (coverage 0.994 vs 0.029).
- **credit-g (OpenML 1067)**: protocol-executability demonstration; its 2% band has nine rows and cannot reach the 10% tier at any width.
- Logs are append-only and scripts skip completed configurations; the experiment matrix is resumable.


## Verification history

`logs/run_tests_v29.log` is the append-only acceptance log; its final block reports `ALL TESTS PASSED`. `build_v30_pass1.log` / `build_v30_pass2.log` are the PDF build logs; `release/verify_extract_compile.log` records the clean-extract compile.
```
