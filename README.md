# Confounding by indication in mandatory risk-assessment policy evaluation

Reproducible analysis code for:

> Choi T, Heo S, Choi W. **Confounding by indication in evaluating mandatory risk
> assessment policy: A propensity score matching analysis of 9,299 Korean
> establishments.** (Submitted to *Accident Analysis & Prevention*.)

A nationally representative, establishment-level propensity score matching (PSM)
study showing that risk-assessment (RA) implementers paradoxically report **more**
occupational injuries — a pattern attributable to **confounding by indication**
(large/hazardous firms are both mandated to perform RA and independently higher
risk) compounded by a **structural positivity violation** (99.5 % RA rate among
100+ worker establishments).

## What this repository contains

| Path | Description |
|------|-------------|
| `0_extract.ipynb` / `1_preprocess.ipynb` / `2_analysis.ipynb` | The notebook pipeline (extraction → variable construction/analytic sample → PSM + ATT + sensitivity + all publication figures). Sanitised for release: outputs cleared; set `KOSHA_BASE` (or run from the project root). `2_analysis` includes a **scikit-learn version guard**, a **canonical-artifact loader** (see Reproducibility note), and an on-screen **`[CANONICAL CHECK] PASS/DRIFT`** verdict against `canonical_values.json`. |
| `analysis_revision.py` | End-to-end script pipeline: propensity score → 1:1 nearest-neighbour caliper matching → bootstrap ATT → six sensitivity analyses (S1–S6) → **overlap weighting (ATO; Li, Morgan & Zaslavsky 2018)** → self-check against `canonical_values.json`. Also **persists `propensity_scores.csv` + `matched_pairs.csv`** (the canonical artifacts). |
| `analysis_supplement.py` | Revision/referee-proofing analyses (2026-06): attrition diagnostics, **multiple imputation (m = 10)** and **selection IPW** for differential complete-case loss, survey-design weighting, fatality outcome, worker-count midpoint and **logit-caliper** checks, 14-covariate (no hazard aggregate) re-run, overlap-population profile, PS collinearity diagnostics. Validates its variable reconstruction against the analytic file before reporting anything. |
| `canonical_values.json` | The durable "source of truth": every headline number in the manuscript, with the analysis environment stamp. |
| `preprocess_meta.json` | Covariate list, sample-flow counts, Cronbach's α, constant variable removed. |
| `results/` | Aggregate output tables (descriptive, balance, ATT, sensitivity, stratified, **overlap weighting**) — group-level statistics only. `results/supplement/` holds the revision-analysis outputs (attrition, MI/IPW, equipoise profile, stratified CIs, PS diagnostics). |
| `figures/` | Publication figures (vector PDF + 300 dpi PNG): Fig 1 conceptual framework (causal DAG **with the reverse-causation path Y→A** + positivity), Fig 2 sample-flow diagram, Fig 3 PS distribution + Love plot, Fig 4 overlap weighting, and a graphical abstract. Provided pre-rendered. |
| `requirements.txt` | Python dependencies. |

## Data availability

**The survey microdata are *not* included in this repository** — they are
confidential third-party data released for research use only:

- **WES-7** — 7th Working Environment Survey (2024), primary dataset, available
  from the Korea Occupational Safety and Health Agency (KOSHA),
  <https://oshri.kosha.or.kr>.
- **KOSHS-9 / KOSHS-10** — 9th (2018) and 10th (2021) Surveys on the Status of
  Occupational Safety and Health, used for cross-validation, available from the
  Korean Ministry of Employment and Labor.

After obtaining the data and reproducing the preprocessing step, place the
analytic files here:

```
output/pre_output/analytic_sample.csv        # N = 9,299 (from preprocessing)
output/pre_output/preprocess_meta.json
output/pooled_raw/koshs9_raw.csv             # cross-validation
output/pooled_raw/koshs10_raw.csv
```

## Reproducing the analysis

```bash
python -m pip install -r requirements.txt
python analysis_revision.py        # full pipeline; writes output/analysis_output/run_revised_<ts>/
python analysis_supplement.py      # revision analyses (requires the canonical artifacts, below)
# or run the notebooks 0 → 1 → 2 (each 2_analysis run writes a self-contained
# output/<date>/run_<time>/ folder with every table and publication figure)
```

`analysis_revision.py` prints a **MANUSCRIPT SYNC MAP** (the exact strings, at
manuscript precision, for the abstract / Table 3 / Table 4 / Results) and a
**self-check**: on first run it creates `canonical_values.json`; on every later
run it asserts the new numbers reproduce it (PASS/FAIL).

## Reproducibility note

The propensity score is fitted with L2-regularised `sklearn`
`LogisticRegression(C=1.0, solver='lbfgs')`. The fitted scores are sensitive at
the ~1e-15 level to the numerical environment — both the `scikit-learn` version
(< 1.6 vs ≥ 1.6) **and the platform BLAS** (e.g., Colab linux/x86 vs macOS/arm64).
Because 1:1 matching is discrete, that 1e-15 perturbation can flip a single
tie-boundary pair (1,234 pairs, D⁺ 239/407 → 240/408) and move the paired-mean
ATT between 0.0575 and 0.0583. Smooth estimands are unaffected: the full-sample
regression, cross-validation contrasts, and **overlap-weighted (ATO) estimates
are bit-identical across platforms**.

**Canonical-artifact pinning (the definitive fix).** `analysis_revision.py`
persists `propensity_scores.csv` and `matched_pairs.csv`. Placing those two files
(plus `canonical_values.json`) in a `canonical_artifacts/` folder at the project
root makes `2_analysis.ipynb` load the pinned scores and pairs instead of
refitting, so **every environment reproduces the manuscript numbers exactly**,
and the notebook prints `[CANONICAL CHECK] PASS`. The artifacts are
establishment-level derivatives of the confidential microdata and are therefore
**not distributed** here — regenerate them with one `analysis_revision.py` run
after obtaining the data. Seed = 42, bootstrap B = 2,000.

## Citation

If you use this code, please cite the article above. A formal citation and DOI
will be added on publication.

## License

Code released under the MIT License (see `LICENSE`). The survey data are governed
by the terms of KOSHA and the Korean Ministry of Employment and Labor.
