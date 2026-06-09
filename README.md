# Confounding by indication in mandatory risk-assessment policy evaluation

Reproducible analysis code for:

> Heo S, Choi T, Choi W. **Confounding by indication in evaluating mandatory risk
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
| `analysis_revision.py` | End-to-end pipeline: propensity score → 1:1 nearest-neighbour caliper matching → bootstrap ATT → six sensitivity analyses (S1–S6) → **overlap weighting (ATO; Li, Morgan & Zaslavsky 2018)** → self-check against `canonical_values.json`. |
| `canonical_values.json` | The durable "source of truth": every headline number in the manuscript, with the analysis environment stamp. |
| `preprocess_meta.json` | Covariate list, sample-flow counts, Cronbach's α, constant variable removed. |
| `results/` | Aggregate output tables (descriptive, balance, ATT, sensitivity, stratified, **overlap weighting**) — group-level statistics only. |
| `figures/` | Publication figures (vector PDF + 300 dpi PNG): Fig 1 conceptual framework (causal DAG + positivity), Fig 2 CONSORT flow, Fig 3 PS distribution + Love plot, Fig 4 ATT forest, Fig 5 overlap weighting, and a graphical abstract. Provided pre-rendered. |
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
python analysis_revision.py      # writes output/analysis_output/run_revised_<timestamp>/
python make_figures.py           # writes figures/ (after analysis_revision.py has run)
```

`analysis_revision.py` prints a **MANUSCRIPT SYNC MAP** (the exact strings, at
manuscript precision, for the abstract / Table 3 / Table 4 / Results) and a
**self-check**: on first run it creates `canonical_values.json`; on every later
run it asserts the new numbers reproduce it (PASS/FAIL).

## Reproducibility note

The propensity score is fitted with L2-regularised `sklearn`
`LogisticRegression(C=1.0, solver='lbfgs')`, whose solver drifts slightly across
`scikit-learn` versions: the original run (scikit-learn 1.3) gave
ATT(any-accident) = 0.0583; scikit-learn ≥ 1.6 gives 0.0575. The matched-pair
**count (1,234)**, **caliper (0.0353)**, **balance (13/15)**, and all adjusted
estimates (S1–S6) are version-stable; only the raw paired-mean ATT moves in the
third decimal. Seed = 42, bootstrap B = 2,000.

## Citation

If you use this code, please cite the article above. A formal citation and DOI
will be added on publication.

## License

Code released under the MIT License (see `LICENSE`). The survey data are governed
by the terms of KOSHA and the Korean Ministry of Employment and Labor.
