#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regenerate the manuscript figures from the analysis outputs.

Run `analysis_revision.py` first; this script reads the most recent
output/analysis_output/run_revised_<timestamp>/ directory (propensity scores,
balance table, ATT table) and preprocess_meta.json (sample flow), and writes
publication figures (PDF + PNG) to ./figures/.

  python make_figures.py
"""
import os, json, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

CODE = os.environ.get("KOSHA_CODE", os.path.dirname(os.path.abspath(__file__)))
runs = sorted(glob.glob(os.path.join(CODE, "output", "analysis_output", "run_revised_*")))
RUN = runs[-1] if runs else None
META = os.path.join(CODE, "output", "pre_output", "preprocess_meta.json")
OUT = os.path.join(CODE, "figures"); os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
INK, ACC, GREY = "#1f3b57", "#c0392b", "#9aa3ab"
LABELS = {
    "log_workers": "Log workers", "hazard_count": "Hazard count",
    "safety_culture": "Safety culture", "b_shift": "Shift work", "b_night": "Night work",
    "b_ptnr": "Subcontractor present", "b_contract": "Contractor status",
    "b_saf_dept": "Safety department", "b_sup_aware": "Supervisor awareness",
    "b_sup_comp": "Supervisor competency", "b_conf_space": "Confined space",
    "b_musc_burd": "Musculoskeletal burden", "r_eld_tot": "Elderly workers (%)",
    "r_frgn_tot": "Foreign workers (%)", "r_fem_tot": "Female workers (%)",
}

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)

def fig1_consort():
    flow = dict(json.load(open(META))["flow"])
    fig, ax = plt.subplots(figsize=(7.2, 5.4)); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    def box(x, y, w, h, t, fc="#eaf1f8", ec=INK, b=False):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x, y, t, ha="center", va="center", fontsize=9,
                fontweight="bold" if b else "normal", color="#16222e")
    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
            mutation_scale=13, lw=1.2, color=INK))
    box(3.4, 9.1, 3.0, 1.0, "7th WES (2024)\nN = 20,262 establishments", b=True)
    arr(3.4, 8.6, 3.4, 7.5)
    box(8.0, 8.05, 3.2, 0.8, "Excluded: missing/invalid\ntreatment status (n = 5,752)", fc="#fdecea", ec=ACC)
    box(3.4, 7.0, 3.0, 0.9, "Valid treatment status\nN = 14,510")
    arr(3.4, 6.55, 3.4, 5.45)
    box(8.0, 6.0, 3.2, 0.8, "Excluded: missing covariate\nvalues (n = 5,211)", fc="#fdecea", ec=ACC)
    box(3.4, 4.95, 3.0, 0.95, "Analytic sample\nN = 9,299", fc="#dce8f5", b=True)
    arr(3.4, 4.48, 1.9, 3.35); arr(3.4, 4.48, 4.9, 3.35)
    box(1.9, 2.85, 2.7, 0.95, "RA implemented\nn = 7,562 (81.3%)", fc="#e7f4ec", ec="#2e8b57")
    box(5.0, 2.85, 2.9, 0.95, "RA not implemented\nn = 1,737 (18.7%)", fc="#fcf3e0", ec="#d79b2b")
    save(fig, "fig_consort_flow")

def fig2_psm():
    ps = pd.read_csv(os.path.join(RUN, "propensity_scores.csv"))
    bal = pd.read_csv(os.path.join(RUN, "table_balance.csv"))
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.4, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    bins = np.linspace(0, 1, 36)
    axA.hist(ps[ps.treatment == 0]["ps"], bins=bins, density=True, alpha=0.6, color=GREY, label="Control (RA not implemented)")
    axA.hist(ps[ps.treatment == 1]["ps"], bins=bins, density=True, alpha=0.55, color=ACC, label="Treated (RA implemented)")
    axA.set_xlabel("Propensity score"); axA.set_ylabel("Density")
    axA.legend(frameon=False, fontsize=7.2, loc="upper left")
    axA.text(-0.02, 1.04, "(A)", transform=axA.transAxes, fontweight="bold", fontsize=11)
    order = bal.iloc[::-1].reset_index(drop=True); yp = np.arange(len(order))
    for xv, c in [(0, "#444"), (0.1, GREY), (-0.1, GREY)]:
        axB.axvline(xv, color=c, ls=("-" if xv == 0 else ":"), lw=0.8)
    axB.scatter(order["SMD_pre"], yp, s=26, color=GREY, label="Before matching", zorder=3)
    axB.scatter(order["SMD_post"], yp, s=26, marker="s", color=INK, label="After matching", zorder=3)
    axB.set_yticks(yp); axB.set_yticklabels([LABELS.get(v, v) for v in order["Variable"]], fontsize=7.4)
    axB.set_xlabel("Standardised mean difference")
    axB.legend(frameon=False, fontsize=7.2, loc="lower right")
    axB.text(-0.02, 1.04, "(B)", transform=axB.transAxes, fontweight="bold", fontsize=11)
    fig.subplots_adjust(wspace=0.45)
    save(fig, "fig_psm_balance")

def fig3_forest():
    att = pd.read_csv(os.path.join(RUN, "table_ATT.csv"))
    names = {"any_accident": "Any accident\n(percentage points)",
             "total_victims_3yr": "Total victims\n(count, 3-yr)",
             "accident_rate": "Accident rate\n(per 100 workers)"}
    fig, ax = plt.subplots(figsize=(6.6, 3.0)); y = np.arange(len(att))[::-1]
    for yi, (_, r) in zip(y, att.iterrows()):
        ax.plot([r.CI_lo, r.CI_hi], [yi, yi], color=INK, lw=1.6, zorder=2)
        for x in (r.CI_lo, r.CI_hi):
            ax.plot([x, x], [yi-0.08, yi+0.08], color=INK, lw=1.4, zorder=2)
        ax.plot(r.ATT, yi, "o", color=ACC, ms=7, zorder=3)
    ax.axvline(0, color="#444", ls="--", lw=0.9, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels([names[o] for o in att.Outcome], fontsize=8.2)
    ax.set_xlabel("ATT (95% CI; outcome-specific units)")
    ax.set_xlim(-0.2, 1.95); ax.set_ylim(-0.6, len(att)-0.4)
    save(fig, "fig_forest")

if __name__ == "__main__":
    fig1_consort()
    if RUN:
        fig2_psm(); fig3_forest()
        print("Figures written to", OUT, "(from", os.path.basename(RUN) + ")")
    else:
        print("CONSORT written. Run analysis_revision.py first to regenerate Fig. 2 and Fig. 3.")
