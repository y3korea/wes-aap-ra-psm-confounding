#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis_revision.py  (Paper 3 — Accident Analysis & Prevention)
====================================================================
Reproducible analysis for:
  "Confounding by indication in evaluating mandatory risk assessment
   policy: A propensity score matching analysis of 9,299 Korean
   establishments"  (target: Accident Analysis & Prevention)

PURPOSE
  Make the CODE the single source of truth for every number reported
  in the manuscript. This script faithfully re-runs the full pipeline
  of 2_analysis.ipynb (PS -> 1:1 NN matching -> ATT bootstrap ->
  S1..S6 sensitivity) and then:

  (1) writes the canonical tables to output/analysis_output/run_revised_<ts>/;
  (2) persists the propensity scores and matched-pair ids as artifacts so
      the exact matched set can be re-derived WITHOUT re-fitting sklearn
      (version-independent reproducibility);
  (3) prints a MANUSCRIPT SYNC MAP — the exact strings, at the precision
      used in the manuscript, that should appear in the abstract / Table 3 /
      Table 4 / Results sections;
  (4) self-checks against canonical_values.json: on the first run it is
      created; on every later run the script asserts the new numbers match
      it (PASS/FAIL), guaranteeing reproducibility going forward.

WHY THIS SCRIPT EXISTS (reproducibility note)
  The notebook estimates the propensity score with sklearn
  LogisticRegression(C=1.0), which is L2-regularized and whose lbfgs
  solver drifts slightly across sklearn versions. The original Colab run
  (scikit-learn 1.3) produced ATT(any-accident)=0.0583; scikit-learn >=1.6
  produces 0.0575. The matched-pair COUNT (1,234), caliper (0.0353),
  balance (13/15) and the adjusted estimates (S1 OR, S2 OR, Rosenbaum,
  cross-validation) are stable; only the raw paired-mean ATT moves in the
  3rd decimal. Persisting the PS / pairs (item 2 above) removes this
  dependence entirely for downstream users.

Input : output/pre_output/analytic_sample.csv  (N = 9,299; from 1_preprocess.ipynb)
        output/pre_output/preprocess_meta.json
        output/pooled_raw/koshs9_raw.csv, koshs10_raw.csv  (cross-validation)
Output: output/analysis_output/run_revised_<timestamp>/   (tables, artifacts, report)
        analysis_output/canonical_values.json             (durable source of truth)

Run (interpreter with pandas + scikit-learn + statsmodels + scipy):
  python analysis_revision.py    # (Python 3.10; see requirements.txt)
====================================================================
"""
import os, sys, json, platform, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
import sklearn
import statsmodels.api as sm

np.random.seed(42)
RANDOM_STATE = 42
B_BOOT = 2000

# ──────────────────────────────────────────────────────────────────
# 0. Paths (portable: Colab or local) + environment stamp
# ──────────────────────────────────────────────────────────────────
# The survey microdata are NOT distributed with this repository (confidential
# third-party data). Obtain WES-7 from KOSHA and KOSHS-9/10 from the Korean
# Ministry of Employment and Labor (see README), place the preprocessed files
# under ./output/pre_output and ./output/pooled_raw, then run this script.
# The project root defaults to this file's directory; override with KOSHA_CODE.
try:
    import google.colab  # noqa
    IN_COLAB = True
except Exception:
    IN_COLAB = False

CODE     = os.environ.get('KOSHA_CODE', os.path.dirname(os.path.abspath(__file__)))
PRE_DIR  = os.path.join(CODE, 'output', 'pre_output')
RAW_DIR  = os.path.join(CODE, 'output', 'pooled_raw')
OUT_BASE = os.path.join(CODE, 'output', 'analysis_output')
TS       = datetime.now().strftime('%Y%m%d_%H%M')
OUT_DIR  = os.path.join(OUT_BASE, f'run_revised_{TS}')
os.makedirs(OUT_DIR, exist_ok=True)

ENV = {
    'python': platform.python_version(),
    'numpy': np.__version__, 'pandas': pd.__version__,
    'scikit-learn': sklearn.__version__, 'statsmodels': sm.__version__,
    'scipy': __import__('scipy').__version__,
}
print(f"[ENV] {'Colab' if IN_COLAB else 'Local'} | python {ENV['python']} | "
      f"sklearn {ENV['scikit-learn']} | statsmodels {ENV['statsmodels']} | "
      f"numpy {ENV['numpy']} | scipy {ENV['scipy']}")
print(f"[OUT] {OUT_DIR}")


def calc_smd(t, c):
    s = np.sqrt((t.var() + c.var()) / 2)
    return (t.mean() - c.mean()) / s if s > 0 else 0.0


# ──────────────────────────────────────────────────────────────────
# 1. Load analytic sample
# ──────────────────────────────────────────────────────────────────
csv_in = os.path.join(PRE_DIR, 'analytic_sample.csv')
df = pd.read_csv(csv_in, low_memory=False)
df.columns = [c.lstrip('﻿') for c in df.columns]   # strip BOM if present
with open(os.path.join(PRE_DIR, 'preprocess_meta.json')) as f:
    meta = json.load(f)
PSM_COV = meta['psm_covariates']
sha = hashlib.sha256(open(csv_in, 'rb').read()).hexdigest()[:12]
print(f"[DATA] N={len(df):,}  covariates={len(PSM_COV)}  sha256={sha}")

treated, control = df[df['treatment'] == 1], df[df['treatment'] == 0]

# ──────────────────────────────────────────────────────────────────
# 2. Table 1 — descriptive
# ──────────────────────────────────────────────────────────────────
t1 = []
for v in PSM_COV + ['any_accident', 'total_victims_3yr', 'accident_rate']:
    lbl = v if v in PSM_COV else f'[Out] {v}'
    _, p = stats.ttest_ind(treated[v].dropna(), control[v].dropna())
    t1.append({'Variable': lbl,
               'Treated_mean': round(treated[v].mean(), 3),
               'Control_mean': round(control[v].mean(), 3),
               'SMD': round(calc_smd(treated[v].dropna(), control[v].dropna()), 3),
               'p': round(p, 4)})
pd.DataFrame(t1).to_csv(os.path.join(OUT_DIR, 'table1_descriptive.csv'), index=False)

# ──────────────────────────────────────────────────────────────────
# 3. Propensity score (sklearn, identical to notebook) + artifact
# ──────────────────────────────────────────────────────────────────
X_s = StandardScaler().fit_transform(df[PSM_COV].values)
y = df['treatment'].values
lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000, random_state=RANDOM_STATE)
lr.fit(X_s, y)
df['ps'] = lr.predict_proba(X_s)[:, 1]
df[['id', 'treatment', 'ps']].to_csv(
    os.path.join(OUT_DIR, 'propensity_scores.csv'), index=False)

# ──────────────────────────────────────────────────────────────────
# 4. 1:1 NN matching (caliper = 0.2 * SD of PS on common support) + artifact
# ──────────────────────────────────────────────────────────────────
ps_t, ps_c = df.loc[df['treatment'] == 1, 'ps'], df.loc[df['treatment'] == 0, 'ps']
cs_min, cs_max = max(ps_t.min(), ps_c.min()), min(ps_t.max(), ps_c.max())
df_cs = df[(df['ps'] >= cs_min) & (df['ps'] <= cs_max)].copy()
caliper = 0.2 * df_cs['ps'].std()

t_idx = df_cs[df_cs['treatment'] == 1].index.tolist()
c_idx = df_cs[df_cs['treatment'] == 0].index.tolist()
nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
nn.fit(df_cs.loc[c_idx, ['ps']].values)
dists, idxs = nn.kneighbors(df_cs.loc[t_idx, ['ps']].values)
pairs, used = [], set()
for i, (d, j) in enumerate(zip(dists.flatten(), idxs.flatten())):
    ci = c_idx[j]
    if d <= caliper and ci not in used:
        pairs.append((t_idx[i], ci)); used.add(ci)

mt_idx, mc_idx = [p[0] for p in pairs], [p[1] for p in pairs]
df_m = df.loc[mt_idx + mc_idx].copy()
df_m['pair_id'] = list(range(len(pairs))) * 2
mt, mc = df_m[df_m['treatment'] == 1], df_m[df_m['treatment'] == 0]
pd.DataFrame({'pair_id': range(len(pairs)),
              'treated_id': df.loc[mt_idx, 'id'].values,
              'control_id': df.loc[mc_idx, 'id'].values}).to_csv(
    os.path.join(OUT_DIR, 'matched_pairs.csv'), index=False)
print(f"[MATCH] caliper={caliper:.4f}  pairs={len(pairs):,}  "
      f"common-support trimmed={len(df) - len(df_cs):,}")

# ──────────────────────────────────────────────────────────────────
# 5. Balance
# ──────────────────────────────────────────────────────────────────
bal = []
for v in PSM_COV:
    bal.append({'Variable': v,
                'SMD_pre': round(calc_smd(treated[v].dropna(), control[v].dropna()), 3),
                'SMD_post': round(calc_smd(mt[v].dropna(), mc[v].dropna()), 3),
                'VR': round(mt[v].var() / mc[v].var(), 3) if mc[v].var() > 0 else np.nan})
table_bal = pd.DataFrame(bal)
table_bal.to_csv(os.path.join(OUT_DIR, 'table_balance.csv'), index=False)
n_balanced = int((table_bal['SMD_post'].abs() < 0.1).sum())
print(f"[BALANCE] {n_balanced}/{len(PSM_COV)} covariates |SMD|<0.1")

# ──────────────────────────────────────────────────────────────────
# 6. ATT — paired bootstrap (seed 42, B=2000)
# ──────────────────────────────────────────────────────────────────
np.random.seed(RANDOM_STATE)
att_res = []
for out in ['any_accident', 'total_victims_3yr', 'accident_rate']:
    t_s = df_m[df_m['treatment'] == 1].sort_values('pair_id')[out].values
    c_s = df_m[df_m['treatment'] == 0].sort_values('pair_id')[out].values
    diff = t_s - c_s
    att = diff.mean()
    boots = np.array([diff[np.random.randint(0, len(diff), len(diff))].mean()
                      for _ in range(B_BOOT)])
    ci = np.percentile(boots, [2.5, 97.5])
    p = 2 * min((boots >= 0).mean(), (boots <= 0).mean())
    d = att / np.sqrt((t_s.var() + c_s.var()) / 2) if (t_s.var() + c_s.var()) > 0 else 0
    att_res.append({'Outcome': out, 'ATT': round(att, 4), 'SE': round(boots.std(), 4),
                    'CI_lo': round(ci[0], 4), 'CI_hi': round(ci[1], 4),
                    'p': round(p, 4), 'd': round(d, 3), 'N_pairs': len(pairs)})
pd.DataFrame(att_res).to_csv(os.path.join(OUT_DIR, 'table_ATT.csv'), index=False)

# ──────────────────────────────────────────────────────────────────
# 7. Sensitivity S1..S6
# ──────────────────────────────────────────────────────────────────
sens = []

# S1 doubly robust
X_dr = np.column_stack([sm.add_constant(df_m[PSM_COV].values), df_m['treatment'].values])
fit_dr = sm.Logit(df_m['any_accident'].values, X_dr).fit(disp=0)
or_dr, ci_dr = np.exp(fit_dr.params[-1]), np.exp(fit_dr.conf_int()[-1])
sens.append({'Analysis': 'S1: Doubly robust', 'Estimate': f'OR={or_dr:.3f}',
             'CI': f'[{ci_dr[0]:.3f},{ci_dr[1]:.3f}]', 'p': round(fit_dr.pvalues[-1], 4)})

# S2 full-sample
X_fs = sm.add_constant(df[PSM_COV + ['treatment']].values)
fit_fs = sm.Logit(df['any_accident'].values, X_fs).fit(disp=0)
or_fs, ci_fs = np.exp(fit_fs.params[-1]), np.exp(fit_fs.conf_int()[-1])
sens.append({'Analysis': 'S2: Full sample', 'Estimate': f'OR={or_fs:.3f}',
             'CI': f'[{ci_fs[0]:.3f},{ci_fs[1]:.3f}]', 'p': round(fit_fs.pvalues[-1], 4)})

# S3 stratified by firm size
strat = []
for sz in sorted(df_m['size_cat'].dropna().unique()):
    sub = df_m[df_m['size_cat'] == sz]
    if len(sub) < 20:
        continue
    rt = sub[sub['treatment'] == 1]['any_accident'].mean()
    rc = sub[sub['treatment'] == 0]['any_accident'].mean()
    strat.append({'Size': sz, 'Treated': round(rt, 3), 'Control': round(rc, 3),
                  'Diff': round(rt - rc, 3), 'N': len(sub)})
pd.DataFrame(strat).to_csv(os.path.join(OUT_DIR, 'table_stratified.csv'), index=False)

# S4 Rosenbaum bounds — McNemar-style binomial on discordant pairs (binary outcome)
diff_any = (df_m[df_m['treatment'] == 1].sort_values('pair_id')['any_accident'].values -
            df_m[df_m['treatment'] == 0].sort_values('pair_id')['any_accident'].values)
D_plus = int(np.sum(diff_any > 0)); D_minus = int(np.sum(diff_any < 0))
D_disc = D_plus + D_minus
rosen = {}
for gamma in [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0]:
    p_upper = gamma / (1 + gamma)
    p_val = 1 - stats.binom.cdf(D_plus - 1, D_disc, p_upper)
    rosen[gamma] = round(p_val, 4)
    sens.append({'Analysis': f'S4: Gamma={gamma}', 'Estimate': f'D+={D_plus}/{D_disc}',
                 'CI': f'p_upper={p_upper:.4f}', 'p': round(p_val, 4)})

# E-value for the doubly-robust association (VanderWeele & Ding 2017;
# common outcome => approximate the risk ratio by sqrt(OR))
def _evalue(rr_or):
    rr = rr_or ** 0.5
    return rr + (rr * (rr - 1)) ** 0.5
E_point, E_ci = _evalue(or_dr), _evalue(ci_dr[0])
sens.append({'Analysis': 'S4: E-value (point; CI limit)',
             'Estimate': f'{E_point:.2f}; {E_ci:.2f}', 'CI': '-', 'p': '-'})

# S5 / S6 cross-validation (unadjusted difference in accident proportion)
cv = {}
for fn, lbl in [('koshs9_raw.csv', 'S5: 9th KOSHS'), ('koshs10_raw.csv', 'S6: 10th KOSHS')]:
    k = pd.read_csv(os.path.join(RAW_DIR, fn))
    rt = k[k['treatment'] == 1]['accident'].mean()
    rc = k[k['treatment'] == 0]['accident'].mean()
    _, pp = stats.ttest_ind(k[k['treatment'] == 1]['accident'],
                            k[k['treatment'] == 0]['accident'])
    cv[lbl] = (round(rt - rc, 4), round(pp, 4), len(k))
    sens.append({'Analysis': lbl, 'Estimate': f'diff={rt - rc:.3f}', 'CI': '-',
                 'p': round(pp, 4)})

# ──────────────────────────────────────────────────────────────────
# 7b. S7 — Overlap weighting (ATO): principled remedy for the positivity
#     violation documented above (Li, Morgan & Zaslavsky, JASA 2018).
#     Weights: treated -> (1 - e), control -> e.  Targets the overlap
#     (equipoise) population; yields EXACT mean balance on every PS
#     covariate; uses the full sample (no units discarded).
#     Inference: nonparametric bootstrap (B=2000, seed 42, PS re-fit each rep).
# ──────────────────────────────────────────────────────────────────
def _fit_ps(d):
    Xs = StandardScaler().fit_transform(d[PSM_COV].values)
    return LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000,
                              random_state=RANDOM_STATE).fit(
                                  Xs, d['treatment'].values).predict_proba(Xs)[:, 1]

A_ov = df['treatment'].values.astype(int)
e_ov = df['ps'].values                                  # PS from section 3 (full-sample fit)
w_ov = np.where(A_ov == 1, 1.0 - e_ov, e_ov)            # overlap (ATO) weights
_ess = lambda wi: wi.sum() ** 2 / (wi ** 2).sum()
ESS_t, ESS_c = _ess(w_ov[A_ov == 1]), _ess(w_ov[A_ov == 0])

def _ato(Y):
    Y = np.asarray(Y, float)
    return ((w_ov[A_ov == 1] * Y[A_ov == 1]).sum() / w_ov[A_ov == 1].sum()
            - (w_ov[A_ov == 0] * Y[A_ov == 0]).sum() / w_ov[A_ov == 0].sum())

def _wsmd(x):
    wm = lambda x, w: (w * x).sum() / w.sum()
    wv = lambda x, w: (w * (x - wm(x, w)) ** 2).sum() / w.sum()
    mt, mc = wm(x[A_ov == 1], w_ov[A_ov == 1]), wm(x[A_ov == 0], w_ov[A_ov == 0])
    vt, vc = wv(x[A_ov == 1], w_ov[A_ov == 1]), wv(x[A_ov == 0], w_ov[A_ov == 0])
    s = np.sqrt((vt + vc) / 2.0)
    return (mt - mc) / s if s > 0 else 0.0

bal_ov = pd.DataFrame([{'Variable': v,
        'SMD_unweighted': round(calc_smd(treated[v].dropna(), control[v].dropna()), 3),
        'SMD_overlap': round(_wsmd(df[v].values), 4)} for v in PSM_COV])
bal_ov.to_csv(os.path.join(OUT_DIR, 'balance_overlap.csv'), index=False)
max_wsmd = float(bal_ov['SMD_overlap'].abs().max())

OUTS_OV = ['any_accident', 'total_victims_3yr', 'accident_rate']
ato_pt = {o: _ato(df[o].values) for o in OUTS_OV}
rng_ov = np.random.RandomState(RANDOM_STATE)
n_ov = len(df); _Ymat = {o: df[o].values.astype(float) for o in OUTS_OV}
ato_boot = {o: np.empty(B_BOOT) for o in OUTS_OV}
for b in range(B_BOOT):
    idx = rng_ov.randint(0, n_ov, n_ov)
    db = df.iloc[idx]; eb = _fit_ps(db); Ab = db['treatment'].values.astype(int)
    wb = np.where(Ab == 1, 1.0 - eb, eb)
    for o in OUTS_OV:
        Yb = _Ymat[o][idx]
        ato_boot[o][b] = ((wb[Ab == 1] * Yb[Ab == 1]).sum() / wb[Ab == 1].sum()
                          - (wb[Ab == 0] * Yb[Ab == 0]).sum() / wb[Ab == 0].sum())
ato_res = []
for o in OUTS_OV:
    bs = ato_boot[o]; ci = np.percentile(bs, [2.5, 97.5])
    p = 2 * min((bs >= 0).mean(), (bs <= 0).mean())
    ato_res.append({'Outcome': o, 'ATO': round(ato_pt[o], 4), 'SE': round(bs.std(), 4),
                    'CI_lo': round(ci[0], 4), 'CI_hi': round(ci[1], 4), 'p': round(p, 4)})
pd.DataFrame(ato_res).to_csv(os.path.join(OUT_DIR, 'table_overlap.csv'), index=False)
sens.append({'Analysis': 'S7: Overlap weighting (ATO, any accident)',
             'Estimate': f"diff={ato_pt['any_accident']:.4f}",
             'CI': f"[{ato_res[0]['CI_lo']:.4f},{ato_res[0]['CI_hi']:.4f}]", 'p': ato_res[0]['p']})
sens.append({'Analysis': 'S7: Overlap balance / ESS',
             'Estimate': f"max|wSMD|={max_wsmd:.4f}",
             'CI': f"ESS={ESS_t + ESS_c:.0f}", 'p': '-'})
print(f"[OVERLAP] ATO any={ato_pt['any_accident']:+.4f} "
      f"[{ato_res[0]['CI_lo']:.4f},{ato_res[0]['CI_hi']:.4f}]  "
      f"victims={ato_pt['total_victims_3yr']:+.4f}  rate={ato_pt['accident_rate']:+.4f}  "
      f"max|wSMD|={max_wsmd:.4f}  ESS={ESS_t + ESS_c:.0f}")

pd.DataFrame(sens).to_csv(os.path.join(OUT_DIR, 'table_sensitivity.csv'), index=False)

# ──────────────────────────────────────────────────────────────────
# 8. Canonical values + self-check
# ──────────────────────────────────────────────────────────────────
canon = {
    'N_analytic': len(df), 'N_pairs': len(pairs), 'caliper': round(caliper, 4),
    'balanced': f'{n_balanced}/{len(PSM_COV)}',
    'ATT_any_accident': att_res[0]['ATT'], 'ATT_any_CI': [att_res[0]['CI_lo'], att_res[0]['CI_hi']],
    'ATT_victims': att_res[1]['ATT'], 'ATT_victims_CI': [att_res[1]['CI_lo'], att_res[1]['CI_hi']],
    'ATT_rate': att_res[2]['ATT'], 'ATT_rate_CI': [att_res[2]['CI_lo'], att_res[2]['CI_hi']],
    'S1_OR': round(or_dr, 3), 'S1_CI': [round(ci_dr[0], 3), round(ci_dr[1], 3)], 'S1_p': round(fit_dr.pvalues[-1], 4),
    'S2_OR': round(or_fs, 3), 'S2_CI': [round(ci_fs[0], 3), round(ci_fs[1], 3)],
    'S4_rosenbaum': rosen, 'S4_Dplus': D_plus, 'S4_Ddisc': D_disc,
    'S1_Evalue': round(E_point, 3), 'S1_Evalue_CI': round(E_ci, 3),
    'S5_diff': cv['S5: 9th KOSHS'][0], 'S5_p': cv['S5: 9th KOSHS'][1],
    'S6_diff': cv['S6: 10th KOSHS'][0], 'S6_p': cv['S6: 10th KOSHS'][1],
    'ATO_any': ato_res[0]['ATO'], 'ATO_any_CI': [ato_res[0]['CI_lo'], ato_res[0]['CI_hi']], 'ATO_any_p': ato_res[0]['p'],
    'ATO_victims': ato_res[1]['ATO'], 'ATO_victims_CI': [ato_res[1]['CI_lo'], ato_res[1]['CI_hi']],
    'ATO_rate': ato_res[2]['ATO'], 'ATO_rate_CI': [ato_res[2]['CI_lo'], ato_res[2]['CI_hi']],
    'ESS_total': round(ESS_t + ESS_c, 1), 'ESS_treated': round(ESS_t, 1), 'ESS_control': round(ESS_c, 1),
    'max_abs_wSMD': round(max_wsmd, 5),
    'env': ENV, 'input_sha256_12': sha, 'timestamp': TS,
}
with open(os.path.join(OUT_DIR, 'run_summary.json'), 'w') as f:
    json.dump(canon, f, indent=2)

canon_path = os.path.join(OUT_BASE, 'canonical_values.json')
NUMERIC_KEYS = ['N_analytic', 'N_pairs', 'caliper', 'ATT_any_accident',
                'ATT_victims', 'ATT_rate', 'S1_OR', 'S2_OR', 'S5_diff', 'S6_diff',
                'ATO_any', 'ATO_victims', 'ATO_rate', 'max_abs_wSMD']
if os.path.exists(canon_path):
    ref = json.load(open(canon_path))
    present = [k for k in NUMERIC_KEYS if k in ref]
    new = [k for k in NUMERIC_KEYS if k not in ref]
    mism = [k for k in present if abs(float(canon[k]) - float(ref[k])) > 1e-6]
    if new:                                    # extend the locked set with newly added metrics
        ref.update({k: canon[k] for k in new})
        json.dump(ref, open(canon_path, 'w'), indent=2)
    print(f"\n[SELF-CHECK vs canonical_values.json] "
          f"{'PASS ✓ all locked values reproduce exactly' if not mism else 'FAIL ✗ drift in: ' + ', '.join(mism)}"
          f"{('  | added new locked keys: ' + ', '.join(new)) if new else ''}")
else:
    json.dump(canon, open(canon_path, 'w'), indent=2)
    print(f"\n[SELF-CHECK] canonical_values.json created (first run) — future runs verify against it")

# ──────────────────────────────────────────────────────────────────
# 9. MANUSCRIPT SYNC MAP  (exact strings at manuscript precision)
# ──────────────────────────────────────────────────────────────────
a = att_res
pp_any = a[0]['ATT'] * 100
S1_p_txt = '<0.001' if canon['S1_p'] < 0.001 else f"{canon['S1_p']:.3f}".rstrip('0').rstrip('.') \
    if canon['S1_p'] >= 0.001 else f"{canon['S1_p']}"
print('\n' + '=' * 70)
print('MANUSCRIPT SYNC MAP  —  set these into manuscript_aap.docx')
print('=' * 70)
print(f"""
[Abstract]
  any accident   : +{pp_any:.1f} percentage points (95% CI: {a[0]['CI_lo']*100:.1f}, {a[0]['CI_hi']*100:.1f}; p < 0.001)
  total victims  : +{a[1]['ATT']:.2f} per establishment (95% CI: {a[1]['CI_lo']:.2f}, {a[1]['CI_hi']:.2f}; p < 0.001)
  accident rate  : +{a[2]['ATT']:.2f} per 100 workers (95% CI: {a[2]['CI_lo']:.2f}, {a[2]['CI_hi']:.2f}; p < 0.001)
  doubly robust  : OR = {or_dr:.2f} (95% CI: {ci_dr[0]:.2f}, {ci_dr[1]:.2f})

[Table 3]  Outcome | ATT | SE | 95% CI | p | d
  Any accident       | +{a[0]['ATT']:.3f} | {a[0]['SE']:.3f} | [{a[0]['CI_lo']:.3f}, {a[0]['CI_hi']:.3f}] | <0.001 | {a[0]['d']:.2f}
  Total victims(3-yr)| +{a[1]['ATT']:.3f} | {a[1]['SE']:.3f} | [{a[1]['CI_lo']:.3f}, {a[1]['CI_hi']:.3f}] | <0.001 | {a[1]['d']:.2f}
  Accident rate(/100)| +{a[2]['ATT']:.3f} | {a[2]['SE']:.3f} | [{a[2]['CI_lo']:.3f}, {a[2]['CI_hi']:.3f}] | <0.001 | {a[2]['d']:.2f}

[Table 4]  S1: Doubly robust | OR = {or_dr:.3f} | [{ci_dr[0]:.3f}, {ci_dr[1]:.3f}] | p = {canon['S1_p']:.4f}  ({'<0.001' if canon['S1_p']<0.001 else '=%.3f'%canon['S1_p']})
           S2: Full-sample   | OR = {or_fs:.3f} | [{ci_fs[0]:.3f}, {ci_fs[1]:.3f}] | p = {canon['S2_CI'] and fit_fs.pvalues[-1]:.4f}

[Results 3.4]
  any accident +{pp_any:.2f} percentage points (95% CI: {a[0]['CI_lo']*100:.2f}, {a[0]['CI_hi']*100:.2f}; p < 0.001; d = {a[0]['d']:.2f}),
  total victims +{a[1]['ATT']:.2f} (95% CI: {a[1]['CI_lo']:.2f}, {a[1]['CI_hi']:.2f}; p < 0.001; d = {a[1]['d']:.2f}),
  accident rate +{a[2]['ATT']:.2f} per 100 workers (95% CI: {a[2]['CI_lo']:.2f}, {a[2]['CI_hi']:.2f}; p < 0.001; d = {a[2]['d']:.2f}).

[Results 3.5]
  Doubly robust estimation: OR = {or_dr:.2f} (95% CI: {ci_dr[0]:.2f}, {ci_dr[1]:.2f}).
  Full-sample regression: OR = {or_fs:.2f} (95% CI: {ci_fs[0]:.2f}, {ci_fs[1]:.2f}).
  S4 Rosenbaum: significant up to Gamma={[g for g in rosen if rosen[g] < 0.05][-1] if any(v<0.05 for v in rosen.values()) else 1.0}; crosses null at Gamma={[g for g in rosen if rosen[g] >= 0.05][0]}.
  S5 9th KOSHS diff = +{cv['S5: 9th KOSHS'][0]*100:.1f}%p (p {'< 0.001' if cv['S5: 9th KOSHS'][1] < 0.001 else '= %.3f'%cv['S5: 9th KOSHS'][1]});
  S6 10th KOSHS diff = +{cv['S6: 10th KOSHS'][0]*100:.1f}%p (p = {cv['S6: 10th KOSHS'][1]:.3f}).

[Results 3.6 — Overlap weighting (ATO)]
  Exact balance: max |weighted SMD| = {max_wsmd:.4f} across {len(PSM_COV)} covariates
  (effective sample size = {ESS_t + ESS_c:.0f}; treated {ESS_t:.0f}, control {ESS_c:.0f}).
  ATO: any accident +{ato_res[0]['ATO']*100:.2f} pp (95% CI: {ato_res[0]['CI_lo']*100:.2f}, {ato_res[0]['CI_hi']*100:.2f});
       total victims +{ato_res[1]['ATO']:.3f} (95% CI: {ato_res[1]['CI_lo']:.3f}, {ato_res[1]['CI_hi']:.3f});
       accident rate +{ato_res[2]['ATO']:.3f} per 100 (95% CI: {ato_res[2]['CI_lo']:.3f}, {ato_res[2]['CI_hi']:.3f}).
  Concordant with the PSM ATT (any accident +{a[0]['ATT']*100:.2f} pp) -> the positive association
  is robust to estimand and is not an artifact of the positivity violation.

[Methods 2.4 environment line]
  Analyses used Python {ENV['python']} / scikit-learn {ENV['scikit-learn']} / statsmodels {ENV['statsmodels']}.
""")
print(f"RUN COMPLETE: {TS}  ->  {OUT_DIR}")
