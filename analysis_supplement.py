#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis_supplement.py  (Paper 3 — Accident Analysis & Prevention, REVISION)
=============================================================================
Supplementary / referee-proofing analyses added at internal review (2026-06-11).
Companion to analysis_revision.py; every number written by this script feeds
the revised manuscript + Supplementary Material. All seeds fixed (42).

Sections
  V .  Reconstruction + validation of covariates on the FULL WES-7 file
       (wes7_raw.csv, N=20,262) against analytic_sample.csv (N=9,299)
  SA.  Attrition diagnostics: included vs excluded, missingness per covariate,
       differential complete-case loss by treatment            (report: M2)
  SB.  Missing-data sensitivity: (i) IPW for complete-case selection,
       (ii) multiple imputation (m=10, Rubin pooling) for the full-sample
       treatment OR                                            (report: M2)
  SC.  Survey-design-weighted sensitivity (wt1)                (report: M4)
  SD.  Severity-restricted outcome: occupational DEATHS        (report: M8)
  SE.  Worker-count midpoint sensitivity for accident rate     (report: m5)
  SF.  Logit-scale caliper re-matching (Austin 2011b)          (report: M6b)
  SG.  Equipoise (overlap) population profile                  (report: M9)
  SH.  Stratified contrasts with Newcombe 95% CIs              (Table upgrade)
  SI.  Skewness summary for victim counts                      (report: m14)
  SJ.  PS-model diagnostics: ridge vs unpenalised refit, collinearity of the
       three covariates with non-estimable SEs                 (report: M6a)

Run:
  python analysis_supplement.py
  (project root defaults to this file's directory; override with KOSHA_CODE)
"""
import os, json, hashlib
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
import sklearn, platform

np.random.seed(42)
SEED = 42
B_MAIN = 2000      # paired bootstraps mirroring analysis_revision.py
B_HEAVY = 1000     # bootstraps that refit models each replicate

CODE = os.environ.get('KOSHA_CODE', os.path.dirname(os.path.abspath(__file__)))
PRE  = os.path.join(CODE, 'output', 'pre_output')
RAW  = os.path.join(CODE, 'output', 'pooled_raw')
R0   = os.path.join(CODE, 'canonical_artifacts')   # 고정 아티팩트(구 run_200455와 동일, 와이프 면역)
TS   = datetime.now().strftime('%Y%m%d_%H%M')
OUT  = os.path.join(CODE, 'output', 'analysis_output', f'run_supplement_{TS}')
os.makedirs(OUT, exist_ok=True)
print(f"[ENV] python {platform.python_version()} sklearn {sklearn.__version__} "
      f"statsmodels {sm.__version__ if hasattr(sm,'__version__') else 'n/a'}")
print(f"[OUT] {OUT}")

J = {}   # master JSON of every number for the manuscript

# ────────────────────────────────────────────────────────────────────
# V. Load + reconstruct + validate
# ────────────────────────────────────────────────────────────────────
an = pd.read_csv(os.path.join(PRE, 'analytic_sample.csv'), low_memory=False)
an.columns = [c.lstrip('﻿') for c in an.columns]
raw = pd.read_csv(os.path.join(RAW, 'wes7_raw.csv'), low_memory=False)
meta = json.load(open(os.path.join(PRE, 'preprocess_meta.json')))
COV = meta['psm_covariates']

MID = {1: 2.5, 2: 12.0, 3: 34.5, 4: 74.5, 5: 150.0}
SIZE_LBL = {1: '1-4', 2: '5-19', 3: '20-49', 4: '50-99', 5: '100+'}
HAZ8 = ['noise_yn','vib_yn','hi_temp_yn','cold_yn','dust_yn','chem_yn',
        'conf_space_yn','musc_burd_yn']
LIK17 = ['mgt_emph_saf','mgt_prior_saf','mgt_value_saf','saf_disc_opp',
         'saf_open_disc','saf_feed_reg','saf_sug_sys','saf_sug_resp',
         'saf_tr_opp','saf_tr_effect','saf_sys_proc','saf_proc_effect',
         'saf_equip_avail','work_place_org','work_fol_proc','work_ref_unsaf',
         'work_vol_saf']

def yn(s):                       # 1=yes→1, 2=no→0, anything else → NaN
    s = pd.to_numeric(s, errors='coerce')
    return s.where(s.isin([1, 2])).map({1: 1.0, 2: 0.0})

r = pd.DataFrame({'id': raw['id']})
r['treatment'] = yn(raw['ra_exe_yn'])
r['size_code'] = pd.to_numeric(raw['r_wrk_tot'], errors='coerce')
r['n_workers'] = r['size_code'].map(MID)
r['log_workers'] = np.log1p(r['n_workers'])                # 1_preprocess: log1p
for c in HAZ8:
    r['b_' + c.replace('_yn', '')] = yn(raw[c])
# 1_preprocess reality: b_noise..b_chem were never constructed, so
# hazard_count = b_conf_space + b_musc_burd (skipna sum -> missing = 0).
r['hazard_count'] = pd.concat([yn(raw['conf_space_yn']),
                               yn(raw['musc_burd_yn'])], axis=1).sum(axis=1)
lik = raw[LIK17].apply(pd.to_numeric, errors='coerce')
lik = lik.where((lik >= 1) & (lik <= 5))
r['safety_culture_all'] = lik.mean(axis=1)                 # mean over available
r['safety_culture_strict'] = np.where(lik.notna().all(axis=1), lik.mean(axis=1), np.nan)
for src, dst in [('shift_yn','b_shift'), ('night_yn','b_night'),
                 ('ptnr_yn','b_ptnr'), ('saf_dept_yn','b_saf_dept')]:
    r[dst] = yn(raw[src])
# 1_preprocess: cont_yn 3-category -> {1,2}=1, 3=0
cont = pd.to_numeric(raw['cont_yn'], errors='coerce')
r['b_contract'] = cont.map({1: 1.0, 2: 1.0, 3: 0.0})
# 1_preprocess: supervisor items dichotomised at Likert >= 4 (NaN preserved)
for src, dst in [('sup_aware_yn','b_sup_aware'), ('sup_comp_yn','b_sup_comp')]:
    v = pd.to_numeric(raw[src], errors='coerce')
    r[dst] = np.where(v.notna(), (v >= 4).astype(float), np.nan)
for c in ['r_eld_tot','r_frgn_tot','r_fem_tot']:
    v = pd.to_numeric(raw[c], errors='coerce')
    r[c] = v.where((v >= 0) & (v <= 100))
vic = raw[['vic_2022_occ','vic_2023_occ','vic_2024_occ']].apply(
    pd.to_numeric, errors='coerce')
dth = raw[['dth_2022_occ','dth_2023_occ','dth_2024_occ']].apply(
    pd.to_numeric, errors='coerce')
r['total_victims_3yr'] = vic.fillna(0).sum(axis=1)
r['total_deaths_3yr']  = dth.fillna(0).sum(axis=1)
r['any_accident'] = (r['total_victims_3yr'] > 0).astype(float)
r['accident_rate'] = r['total_victims_3yr'] / r['n_workers'] * 100
r['wt1'] = pd.to_numeric(raw['wt1'], errors='coerce')
r['wt2'] = pd.to_numeric(raw['wt2'], errors='coerce')
r['ksic2'] = raw['ksic2']

# choose safety_culture variant by validating against analytic_sample
m = r.merge(an[['id','treatment','log_workers','hazard_count','safety_culture',
                'b_shift','b_night','b_ptnr','b_contract','b_saf_dept',
                'b_sup_aware','b_sup_comp','b_conf_space','b_musc_burd',
                'r_eld_tot','r_frgn_tot','r_fem_tot',
                'any_accident','total_victims_3yr','accident_rate',
                'total_deaths_3yr','n_workers']],
            on='id', suffixes=('_rec', '_an'), how='inner')
assert len(m) == len(an) == 9299, f'id merge failed: {len(m)}'
sc_all  = np.nanmax(np.abs(m['safety_culture_all'] - m['safety_culture_an'])) \
    if 'safety_culture_an' in m else np.nan
# column names after merge: analytic side keeps original names where no clash
def col(side, name):
    for cand in (f'{name}_{side}', name):
        if cand in m.columns:
            return m[cand]
    raise KeyError(name)

checks, fails = {}, []
pairs_to_check = [('treatment','treatment'), ('log_workers','log_workers'),
                  ('hazard_count','hazard_count'),
                  ('b_shift','b_shift'), ('b_night','b_night'),
                  ('b_ptnr','b_ptnr'), ('b_contract','b_contract'),
                  ('b_saf_dept','b_saf_dept'), ('b_sup_aware','b_sup_aware'),
                  ('b_sup_comp','b_sup_comp'), ('b_conf_space','b_conf_space'),
                  ('b_musc_burd','b_musc_burd'),
                  ('r_eld_tot','r_eld_tot'), ('r_frgn_tot','r_frgn_tot'),
                  ('r_fem_tot','r_fem_tot'), ('any_accident','any_accident'),
                  ('total_victims_3yr','total_victims_3yr'),
                  ('accident_rate','accident_rate'),
                  ('total_deaths_3yr','total_deaths_3yr'),
                  ('n_workers','n_workers')]
for rec, anm in pairs_to_check:
    d = np.nanmax(np.abs(col('rec', rec).astype(float).values -
                         col('an', anm).astype(float).values))
    checks[rec] = float(d)
    if not (d < 1e-6):
        fails.append((rec, d))
for variant in ['safety_culture_all', 'safety_culture_strict']:
    d = np.nanmax(np.abs(m[variant].values - m['safety_culture'].values))
    checks[variant] = float(d)
sc_use = 'safety_culture_all' if checks['safety_culture_all'] < 1e-6 else (
         'safety_culture_strict' if checks['safety_culture_strict'] < 1e-6 else None)
print('[VALIDATE] max|reconstructed - analytic| per variable:')
for k, v in checks.items():
    print(f'   {k:24s} {v:.2e}')
print(f'[VALIDATE] safety_culture variant matching analytic: {sc_use}')
if fails or sc_use is None:
    print(f'[VALIDATE] *** FAILURES: {fails}  sc={sc_use} — STOPPING (no numbers '
          f'from unvalidated reconstruction will be reported)')
    raise SystemExit(1)
r['safety_culture'] = r[sc_use]
J['validation'] = {'max_abs_diff': checks, 'safety_culture_variant': sc_use}

# ────────────────────────────────────────────────────────────────────
# SA. Attrition diagnostics
# ────────────────────────────────────────────────────────────────────
r['known_trt'] = r['treatment'].notna()
kt = r[r['known_trt']].copy()                       # N = 14,510 expected
kt['complete'] = kt[COV].notna().all(axis=1)
inc, exc = kt[kt['complete']], kt[~kt['complete']]
assert len(kt) == 14510 and len(inc) == 9299, (len(kt), len(inc))

J['attrition'] = {
    'N_total': int(len(r)), 'N_missing_trt': int((~r['known_trt']).sum()),
    'N_known_trt': int(len(kt)), 'N_complete': int(len(inc)),
    'N_excluded_cov': int(len(exc)),
    'trt_share_known': float(kt['treatment'].mean()),
    'trt_share_complete': float(inc['treatment'].mean()),
    'trt_share_excluded': float(exc['treatment'].mean()),
    'excl_rate_treated': float(1 - inc['treatment'].sum() / kt['treatment'].sum()),
    'excl_rate_control': float(1 - (1 - inc['treatment']).sum()
                               / (1 - kt['treatment']).sum()),
}
def smd(a, b):
    a, b = a.dropna(), b.dropna()
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0

rows = []
for v, lbl in [('treatment','RA implemented'), ('any_accident','Any accident'),
               ('total_victims_3yr','Total victims (3-yr)'),
               ('n_workers','Workers (midpoint)'), ('log_workers','Log workers'),
               ('hazard_count','Hazard count'), ('safety_culture','Safety culture'),
               ('r_fem_tot','Female workers %')]:
    rows.append({'Variable': lbl,
                 'Included_mean': round(float(inc[v].mean()), 3),
                 'Excluded_mean': round(float(exc[v].mean()), 3),
                 'Excluded_nonmissing_n': int(exc[v].notna().sum()),
                 'SMD_inc_vs_exc': round(smd(inc[v], exc[v]), 3)})
for k_, lbl in SIZE_LBL.items():
    rows.append({'Variable': f'Size {lbl} (%)',
                 'Included_mean': round(float((inc['size_code'] == k_).mean()*100), 1),
                 'Excluded_mean': round(float((exc['size_code'] == k_).mean()*100), 1),
                 'Excluded_nonmissing_n': int(exc['size_code'].notna().sum()),
                 'SMD_inc_vs_exc': ''})
tabSA = pd.DataFrame(rows)
tabSA.to_csv(os.path.join(OUT, 'suppA_included_vs_excluded.csv'), index=False)

missrows = []
for v in COV:
    missrows.append({'Covariate': v,
        'pct_missing_treated': round(float(kt.loc[kt['treatment']==1, v].isna().mean()*100), 1),
        'pct_missing_control': round(float(kt.loc[kt['treatment']==0, v].isna().mean()*100), 1)})
tabSAm = pd.DataFrame(missrows).sort_values('pct_missing_control', ascending=False)
tabSAm.to_csv(os.path.join(OUT, 'suppA_missingness_by_covariate.csv'), index=False)
# size profile of the missing-treatment group (MNAR mechanism evidence)
mt_ = r[~r['known_trt']]
J['attrition']['missing_trt_size_dist'] = {SIZE_LBL[k]: round(float(
    (mt_['size_code'] == k).mean()*100), 1) for k in SIZE_LBL}
J['attrition']['known_trt_size_dist'] = {SIZE_LBL[k]: round(float(
    (kt['size_code'] == k).mean()*100), 1) for k in SIZE_LBL}
J['attrition']['top_missing_covariates'] = tabSAm.head(3).to_dict('records')
print(f"[SA] excluded-vs-included treated share "
      f"{J['attrition']['trt_share_excluded']:.3f} vs {J['attrition']['trt_share_complete']:.3f}; "
      f"excl rate T {J['attrition']['excl_rate_treated']:.3f} C {J['attrition']['excl_rate_control']:.3f}")

# ────────────────────────────────────────────────────────────────────
# SB. Missing-data sensitivity (IPW + MI) for the full-sample OR (S2 analogue)
# ────────────────────────────────────────────────────────────────────
kt1 = kt.copy()
kt1['ind1'] = kt1['ksic2'].astype(str).str[0]
sel_X = pd.get_dummies(kt1[['ind1']], drop_first=True).astype(float)
sel_X['treatment'] = kt1['treatment'].values
sel_X['any_accident'] = kt1['any_accident'].values
for k_ in [2, 3, 4, 5]:
    sel_X[f'size_{k_}'] = (kt1['size_code'] == k_).astype(float)
sel_X = sm.add_constant(sel_X, has_constant='add')
sel_y = kt1['complete'].astype(float).values
sel_fit = sm.Logit(sel_y, sel_X.values).fit(disp=0, maxiter=200)
phat = np.clip(sel_fit.predict(sel_X.values), 0.02, 0.98)
kt1['w_sel'] = np.where(kt1['complete'], 1.0 / phat, 0.0)

def fullsample_or(d, w=None):
    X = sm.add_constant(d[COV + ['treatment']].astype(float).values)
    y = d['any_accident'].astype(float).values
    if w is None:
        fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
    else:
        fit = sm.GLM(y, X, family=sm.families.Binomial(),
                     var_weights=np.asarray(w, float)).fit(maxiter=200)
    return float(fit.params[-1])

inc1 = kt1[kt1['complete']].copy()
lor_ipw = fullsample_or(inc1, w=inc1['w_sel'].values)
rng = np.random.RandomState(SEED)
boot_ipw = []
idx_all = np.arange(len(kt1))
for b in range(B_HEAVY):
    bi = rng.randint(0, len(kt1), len(kt1))
    db = kt1.iloc[bi]
    try:
        Xb = pd.get_dummies(db[['ind1']], drop_first=True).astype(float)
        Xb['treatment'] = db['treatment'].values
        Xb['any_accident'] = db['any_accident'].values
        for k_ in [2, 3, 4, 5]:
            Xb[f'size_{k_}'] = (db['size_code'] == k_).astype(float)
        Xb = sm.add_constant(Xb, has_constant='add')
        fb = sm.Logit(db['complete'].astype(float).values, Xb.values).fit(
            disp=0, maxiter=200)
        pb = np.clip(fb.predict(Xb.values), 0.02, 0.98)
        dcb = db[db['complete']].copy()
        wb = 1.0 / pb[db['complete'].values.astype(bool)]
        boot_ipw.append(fullsample_or(dcb, w=wb))
    except Exception:
        continue
boot_ipw = np.array(boot_ipw)
J['ipw'] = {'OR': float(np.exp(lor_ipw)),
            'CI': [float(np.exp(np.percentile(boot_ipw, 2.5))),
                   float(np.exp(np.percentile(boot_ipw, 97.5)))],
            'B_effective': int(len(boot_ipw))}
print(f"[SB-IPW] OR={J['ipw']['OR']:.3f} CI={J['ipw']['CI'][0]:.3f}-{J['ipw']['CI'][1]:.3f}")

# MI (m=10): impute the 15 covariates on N=14,510; treatment+outcome as predictors
M_IMP = 10
imp_cols = COV + ['treatment', 'any_accident', 'log_workers']
imp_cols = list(dict.fromkeys(imp_cols))
base_mat = kt1[imp_cols].astype(float)
lors, vars_ = [], []
for mi_ in range(M_IMP):
    imp = IterativeImputer(max_iter=10, random_state=SEED + mi_,
                           sample_posterior=True)
    arr = imp.fit_transform(base_mat.values)
    dimp = pd.DataFrame(arr, columns=imp_cols)
    # binary covariates back to {0,1}
    for c in [c for c in COV if c.startswith('b_')]:
        dimp[c] = (dimp[c] > 0.5).astype(float)
    dimp['treatment'] = kt1['treatment'].values        # observed, never imputed
    dimp['any_accident'] = kt1['any_accident'].values  # observed, never imputed
    X = sm.add_constant(dimp[COV + ['treatment']].values)
    fit = sm.Logit(dimp['any_accident'].values, X).fit(disp=0, maxiter=200)
    lors.append(float(fit.params[-1]))
    vars_.append(float(fit.bse[-1]) ** 2)
qbar, ubar = np.mean(lors), np.mean(vars_)
bvar = np.var(lors, ddof=1)
tvar = ubar + (1 + 1 / M_IMP) * bvar
se_mi = np.sqrt(tvar)
J['mi'] = {'OR': float(np.exp(qbar)),
           'CI': [float(np.exp(qbar - 1.96 * se_mi)),
                  float(np.exp(qbar + 1.96 * se_mi))], 'm': M_IMP}
print(f"[SB-MI] OR={J['mi']['OR']:.3f} CI={J['mi']['CI'][0]:.3f}-{J['mi']['CI'][1]:.3f}")

# ────────────────────────────────────────────────────────────────────
# SC. Survey-design-weighted sensitivity (wt1; establishment weight)
# ────────────────────────────────────────────────────────────────────
an2 = an.copy()
J['weights_desc'] = {'wt1_sum_analytic': float(an2['wt1'].sum()),
                     'wt2_sum_analytic': float(an2['wt2'].sum()),
                     'wt1_sum_raw': float(r['wt1'].sum()),
                     'wt2_sum_raw': float(r['wt2'].sum())}
w = an2['wt1'].astype(float).values
A = an2['treatment'].values.astype(int)
y_any = an2['any_accident'].astype(float).values
wdiff = (np.average(y_any[A == 1], weights=w[A == 1])
         - np.average(y_any[A == 0], weights=w[A == 0]))
lor_w = fullsample_or(an2, w=w / w.mean())
rng = np.random.RandomState(SEED)
bd, bo = [], []
for b in range(B_HEAVY):
    bi = rng.randint(0, len(an2), len(an2))
    db = an2.iloc[bi]; wb = db['wt1'].astype(float).values
    Ab = db['treatment'].values.astype(int)
    yb = db['any_accident'].astype(float).values
    bd.append(np.average(yb[Ab == 1], weights=wb[Ab == 1])
              - np.average(yb[Ab == 0], weights=wb[Ab == 0]))
    try:
        bo.append(fullsample_or(db, w=wb / wb.mean()))
    except Exception:
        pass
J['weighted'] = {'crude_diff': float(wdiff),
                 'crude_diff_CI': [float(np.percentile(bd, 2.5)),
                                   float(np.percentile(bd, 97.5))],
                 'OR': float(np.exp(lor_w)),
                 'OR_CI': [float(np.exp(np.percentile(bo, 2.5))),
                           float(np.exp(np.percentile(bo, 97.5)))],
                 'unweighted_crude_diff': float(y_any[A == 1].mean()
                                                - y_any[A == 0].mean())}
print(f"[SC] weighted crude diff={wdiff:+.4f}  weighted OR={J['weighted']['OR']:.3f}")

# ────────────────────────────────────────────────────────────────────
# SD. Deaths (severity-restricted outcome)
# ────────────────────────────────────────────────────────────────────
pairs = pd.read_csv(os.path.join(R0, 'matched_pairs.csv'))
an_idx = an2.set_index('id')
t_d = an_idx.loc[pairs['treated_id'], 'total_deaths_3yr'].values.astype(float)
c_d = an_idx.loc[pairs['control_id'], 'total_deaths_3yr'].values.astype(float)
# self-check: reproduce locked ATT from stored pairs
t_anyacc = an_idx.loc[pairs['treated_id'], 'any_accident'].values.astype(float)
c_anyacc = an_idx.loc[pairs['control_id'], 'any_accident'].values.astype(float)
att_check = float((t_anyacc - c_anyacc).mean())
assert abs(att_check - 0.0575) < 5e-4, att_check
J['pairs_selfcheck_ATT_any'] = att_check

def paired_boot(diff, B=B_MAIN, seed=SEED):
    rng = np.random.RandomState(seed)
    bs = np.array([diff[rng.randint(0, len(diff), len(diff))].mean()
                   for _ in range(B)])
    return ([float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            float(2 * min((bs >= 0).mean(), (bs <= 0).mean())))

d_any_t, d_any_c = (t_d > 0).astype(float), (c_d > 0).astype(float)
ci_d, p_d = paired_boot(d_any_t - d_any_c)
ps0 = pd.read_csv(os.path.join(R0, 'propensity_scores.csv')).set_index('id')
e_full = ps0.loc[an2['id'], 'ps'].values
w_ov = np.where(A == 1, 1 - e_full, e_full)
y_dth = (an2['total_deaths_3yr'].values > 0).astype(float)
ato_dth = (np.average(y_dth[A == 1], weights=w_ov[A == 1])
           - np.average(y_dth[A == 0], weights=w_ov[A == 0]))
J['deaths'] = {
    'n_estab_with_death_analytic': int((an2['total_deaths_3yr'] > 0).sum()),
    'total_deaths_analytic': float(an2['total_deaths_3yr'].sum()),
    'deaths_treated_matched': float(t_d.sum()), 'deaths_control_matched': float(c_d.sum()),
    'n_with_death_treated_matched': int((t_d > 0).sum()),
    'n_with_death_control_matched': int((c_d > 0).sum()),
    'ATT_any_death': float((d_any_t - d_any_c).mean()),
    'ATT_any_death_CI': ci_d, 'ATT_any_death_p': p_d,
    'ATO_any_death': float(ato_dth),
    'any_death_rate_treated_full': float(y_dth[A == 1].mean()),
    'any_death_rate_control_full': float(y_dth[A == 0].mean())}
print(f"[SD] deaths matched T={t_d.sum():.0f} C={c_d.sum():.0f}  "
      f"ATT any-death={J['deaths']['ATT_any_death']:+.5f} {ci_d} p={p_d:.3f}")

# ────────────────────────────────────────────────────────────────────
# SE. Midpoint sensitivity for accident rate (matched pairs fixed)
# ────────────────────────────────────────────────────────────────────
J['midpoint'] = {}
for top, lbl in [(120.0, 'mid120'), (200.0, 'mid200'), (150.0, 'mid150_base')]:
    nw_t = an_idx.loc[pairs['treated_id'], 'n_workers'].astype(float).replace(150.0, top)
    nw_c = an_idx.loc[pairs['control_id'], 'n_workers'].astype(float).replace(150.0, top)
    rt_t = an_idx.loc[pairs['treated_id'], 'total_victims_3yr'].values / nw_t.values * 100
    rt_c = an_idx.loc[pairs['control_id'], 'total_victims_3yr'].values / nw_c.values * 100
    diff = rt_t - rt_c
    ci, p = paired_boot(diff)
    J['midpoint'][lbl] = {'ATT_rate': float(diff.mean()), 'CI': ci, 'p': p}
    print(f"[SE] {lbl}: ATT rate={diff.mean():+.3f} {ci}")

# ────────────────────────────────────────────────────────────────────
# SF. Logit-scale caliper re-matching (Austin 2011b)
# ────────────────────────────────────────────────────────────────────
df = an2.copy()
df['ps'] = e_full
eps = 1e-12
df['lps'] = np.log(np.clip(df['ps'], eps, 1 - eps) /
                   (1 - np.clip(df['ps'], eps, 1 - eps)))
ps_t = df.loc[df['treatment'] == 1, 'ps']; ps_c = df.loc[df['treatment'] == 0, 'ps']
cs_min, cs_max = max(ps_t.min(), ps_c.min()), min(ps_t.max(), ps_c.max())
df_cs = df[(df['ps'] >= cs_min) & (df['ps'] <= cs_max)].copy()

def match_on(colname, caliper_val, dat):
    t_idx = dat[dat['treatment'] == 1].index.tolist()
    c_idx = dat[dat['treatment'] == 0].index.tolist()
    nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
    nn.fit(dat.loc[c_idx, [colname]].values)
    dists, idxs = nn.kneighbors(dat.loc[t_idx, [colname]].values)
    prs, used = [], set()
    for i, (d_, j) in enumerate(zip(dists.flatten(), idxs.flatten())):
        ci_ = c_idx[j]
        if d_ <= caliper_val and ci_ not in used:
            prs.append((t_idx[i], ci_)); used.add(ci_)
    return prs

cal_logit = 0.2 * df_cs['lps'].std()
prs_l = match_on('lps', cal_logit, df_cs)
mt_i = [p[0] for p in prs_l]; mc_i = [p[1] for p in prs_l]
diff_l = (df.loc[mt_i, 'any_accident'].values
          - df.loc[mc_i, 'any_accident'].values)
ci_l, p_l = paired_boot(diff_l)
nbal = 0
for v in COV:
    a_, b_ = df.loc[mt_i, v], df.loc[mc_i, v]
    if abs(smd(a_, b_)) < 0.1:
        nbal += 1
J['logit_caliper'] = {'caliper_logit': float(cal_logit),
                      'N_pairs': int(len(prs_l)),
                      'ATT_any': float(diff_l.mean()), 'CI': ci_l, 'p': p_l,
                      'balanced': f'{nbal}/{len(COV)}'}
print(f"[SF] logit caliper={cal_logit:.4f} pairs={len(prs_l)} "
      f"ATT any={diff_l.mean():+.4f} {ci_l} balanced {nbal}/{len(COV)}")

# ────────────────────────────────────────────────────────────────────
# SG. Equipoise (overlap) population profile
# ────────────────────────────────────────────────────────────────────
df['w_ov'] = w_ov
prof = []
size_lbls = df['size_cat'].astype(str)
for k_, lbl in SIZE_LBL.items():
    mask = (size_lbls == lbl)
    prof.append({'Size': lbl,
                 'share_unweighted_pct': round(float(mask.mean() * 100), 1),
                 'share_overlap_weighted_pct': round(float(
                     df.loc[mask, 'w_ov'].sum() / df['w_ov'].sum() * 100), 1)})
tabSG = pd.DataFrame(prof)
wmean = lambda v: float(np.average(df[v].values.astype(float), weights=df['w_ov']))
J['equipoise'] = {'size_profile': prof,
                  'wmean_log_workers': wmean('log_workers'),
                  'wmean_workers_midpoint': wmean('n_workers'),
                  'wmean_hazard_count': wmean('hazard_count'),
                  'wmean_safety_culture': wmean('safety_culture'),
                  'unw_mean_log_workers': float(df['log_workers'].mean())}
tabSG.to_csv(os.path.join(OUT, 'suppG_equipoise_profile.csv'), index=False)
print('[SG]', tabSG.to_dict('records'))

# ────────────────────────────────────────────────────────────────────
# SH. Stratified contrasts (matched sample) with Newcombe 95% CIs
# ────────────────────────────────────────────────────────────────────
mt_ids = pairs['treated_id']; mc_ids = pairs['control_id']
dm = pd.concat([an_idx.loc[mt_ids].assign(treatment=1),
                an_idx.loc[mc_ids].assign(treatment=0)])
def newcombe(p1, n1, p2, n2, z=1.96):
    def wilson(p, n):
        den = 1 + z**2/n
        ctr = (p + z**2/(2*n)) / den
        hw = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / den
        return ctr - hw, ctr + hw
    l1, u1 = wilson(p1, n1); l2, u2 = wilson(p2, n2)
    d = p1 - p2
    return d - np.sqrt((p1-l1)**2 + (u2-p2)**2), d + np.sqrt((u1-p1)**2 + (p2-l2)**2)
sh = []
for lbl in ['1-4', '5-19', '20-49', '50-99', '100+']:
    sub = dm[dm['size_cat'].astype(str) == lbl]
    n1 = int((sub['treatment'] == 1).sum()); n0 = int((sub['treatment'] == 0).sum())
    if min(n1, n0) < 10:
        sh.append({'Size': lbl, 'n_treated': n1, 'n_control': n0,
                   'diff': None, 'CI_lo': None, 'CI_hi': None}); continue
    p1 = float(sub.loc[sub['treatment'] == 1, 'any_accident'].mean())
    p0 = float(sub.loc[sub['treatment'] == 0, 'any_accident'].mean())
    lo, hi = newcombe(p1, n1, p0, n0)
    sh.append({'Size': lbl, 'n_treated': n1, 'n_control': n0,
               'diff': round(p1 - p0, 3), 'CI_lo': round(lo, 3), 'CI_hi': round(hi, 3)})
tabSH = pd.DataFrame(sh)
tabSH.to_csv(os.path.join(OUT, 'suppH_stratified_CIs.csv'), index=False)
J['stratified'] = sh
print('[SH]', sh)

# ────────────────────────────────────────────────────────────────────
# SI. Victim-count skewness
# ────────────────────────────────────────────────────────────────────
tr, co = an2[an2['treatment'] == 1], an2[an2['treatment'] == 0]
J['victims_dist'] = {
    'treated_median': float(tr['total_victims_3yr'].median()),
    'treated_p75': float(tr['total_victims_3yr'].quantile(.75)),
    'treated_p99': float(tr['total_victims_3yr'].quantile(.99)),
    'treated_max': float(tr['total_victims_3yr'].max()),
    'control_median': float(co['total_victims_3yr'].median()),
    'control_p75': float(co['total_victims_3yr'].quantile(.75)),
    'control_p99': float(co['total_victims_3yr'].quantile(.99)),
    'control_max': float(co['total_victims_3yr'].max())}
print('[SI]', J['victims_dist'])

# ────────────────────────────────────────────────────────────────────
# SJ. PS-model diagnostics: ridge coefficients + collinearity of the three
#     covariates with non-estimable SEs in the unpenalised refit
# ────────────────────────────────────────────────────────────────────
scaler = StandardScaler().fit(an2[COV].values)
Xs = scaler.transform(an2[COV].values)
lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000, random_state=SEED)
lr.fit(Xs, an2['treatment'].values)
ps_re = lr.predict_proba(Xs)[:, 1]
J['ps_refit_max_dev_from_locked'] = float(np.max(np.abs(ps_re - e_full)))
ridge_coef = dict(zip(COV, [float(c) for c in lr.coef_[0]]))
corr_hc = an2[['hazard_count', 'b_conf_space', 'b_musc_burd']].corr()
Xs_df = pd.DataFrame(Xs, columns=COV)
vifs = {}
for v in ['hazard_count', 'b_conf_space', 'b_musc_burd', 'b_saf_dept']:
    others = [c for c in COV if c != v]
    fit_ = sm.OLS(Xs_df[v].values, sm.add_constant(Xs_df[others].values)).fit()
    vifs[v] = float(1 / (1 - fit_.rsquared))
J['ps_diag'] = {'ridge_coef': ridge_coef, 'vif': vifs,
                'corr_hazard_conf': float(corr_hc.loc['hazard_count','b_conf_space']),
                'corr_hazard_musc': float(corr_hc.loc['hazard_count','b_musc_burd'])}
pd.DataFrame({'Variable': COV,
              'ridge_coef_std': [round(ridge_coef[v], 4) for v in COV]}).to_csv(
    os.path.join(OUT, 'suppJ_ps_ridge_coefficients.csv'), index=False)
# exact-collinearity check: hazard_count == b_conf_space + b_musc_burd ?
J['ps_diag']['hazard_eq_sum_two'] = bool(np.allclose(
    an2['hazard_count'].values,
    an2['b_conf_space'].values + an2['b_musc_burd'].values))
print('[SJ] VIF:', {k: round(v_, 1) for k, v_ in vifs.items()},
      'hazard==conf+musc:', J['ps_diag']['hazard_eq_sum_two'],
      'max PS dev vs locked:', f"{J['ps_refit_max_dev_from_locked']:.2e}")

# ────────────────────────────────────────────────────────────────────
# SK. Sensitivity: drop the redundant aggregate (hazard_count) -> 14 covariates,
#     refit PS, re-match (0.2*SD(PS) caliper, common support), ATT any-accident
# ────────────────────────────────────────────────────────────────────
COV14 = [c for c in COV if c != 'hazard_count']
Xs14 = StandardScaler().fit_transform(an2[COV14].values)
lr14 = LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000, random_state=SEED)
lr14.fit(Xs14, an2['treatment'].values)
df14 = an2.copy(); df14['ps'] = lr14.predict_proba(Xs14)[:, 1]
pt, pc = df14.loc[df14['treatment'] == 1, 'ps'], df14.loc[df14['treatment'] == 0, 'ps']
lo14, hi14 = max(pt.min(), pc.min()), min(pt.max(), pc.max())
d14 = df14[(df14['ps'] >= lo14) & (df14['ps'] <= hi14)].copy()
cal14 = 0.2 * d14['ps'].std()
prs14 = match_on('ps', cal14, d14)
diff14 = (df14.loc[[p[0] for p in prs14], 'any_accident'].values
          - df14.loc[[p[1] for p in prs14], 'any_accident'].values)
ci14, p14 = paired_boot(diff14)
nb14 = sum(1 for v in COV14 if abs(smd(df14.loc[[p[0] for p in prs14], v],
                                       df14.loc[[p[1] for p in prs14], v])) < 0.1)
J['drop_hazard_count'] = {'caliper': float(cal14), 'N_pairs': int(len(prs14)),
                          'ATT_any': float(diff14.mean()), 'CI': ci14, 'p': p14,
                          'balanced': f'{nb14}/{len(COV14)}'}
print(f"[SK] 14-cov (no hazard_count): pairs={len(prs14)} "
      f"ATT any={diff14.mean():+.4f} {ci14} balanced {nb14}/{len(COV14)}")

# candidate-screen replication for the supplement codebook
cand_map = {'b_overtime': yn(raw['ovt_yn']), 'b_saf_com': yn(raw['saf_com_yn']),
            'b_saf_mgr': yn(raw['saf_mgr_yn']), 'b_hlth_mgr': yn(raw['hlth_mgr_yn']),
            'b_saf_rep': yn(raw['saf_rep_yn']), 'b_saf_sup': yn(raw['saf_sup_yn'])}
for k_, v_ in cand_map.items():
    r[k_] = v_
kt_all = r[r['known_trt']]
screen = {c: round(float(kt_all[c].notna().mean()), 3)
          for c in list(cand_map) + COV}
J['candidate_screen_valid_pct'] = screen
print('[SK] candidate valid% (<0.5 dropped):',
      {k: v for k, v in screen.items() if v < 0.5})

# ────────────────────────────────────────────────────────────────────
with open(os.path.join(OUT, 'supplement_values.json'), 'w') as f:
    json.dump(J, f, indent=1, ensure_ascii=False)
print(f'\nDONE -> {OUT}/supplement_values.json')
