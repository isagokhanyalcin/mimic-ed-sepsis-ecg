"""Manuscript figures from the aggregate result files only.  python 04_figures.py results figures"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R, F = sys.argv[1], sys.argv[2]; os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
BLUE, GREY, RED = "#1f5fbf", "#8a8a8a", "#c2410c"
fl = json.load(open(f"{R}/flow.json"))

# Figure 1: flow diagram
fig, ax = plt.subplots(figsize=(6.6, 7.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 15)
steps = [("ed_stays", "ED stays in MIMIC-IV-ED, 2011–2019"), ("admitted", "Adults admitted to hospital from the ED"),
         ("not_transfer_in", "Not transferred from another hospital"), ("suspected_infection", "Suspected infection\n(blood culture and antibiotic)"),
         ("sepsis_primary", "Sepsis (acute organ dysfunction)"), ("sepsis_with_ed_ecg", "12-lead ECG during the ED stay"),
         ("valid_axes", "Not paced, valid QRS and T axes"), ("first_visit_per_patient", "Study cohort: first visit per patient")]
excl = {1: f"{fl['ed_stays'] - fl['admitted']:,} not admitted", 2: f"{fl['admitted'] - fl['not_transfer_in']:,} transferred in",
        3: f"{fl['not_transfer_in'] - fl['suspected_infection']:,} no suspected infection", 4: f"{fl['suspected_infection'] - fl['sepsis_primary']:,} no organ dysfunction",
        5: f"{fl['sepsis_primary'] - fl['sepsis_with_ed_ecg']:,} no ECG in the ED", 6: f"{fl['sepsis_with_ed_ecg'] - fl['not_paced']:,} paced\n{fl['not_paced'] - fl['valid_axes']:,} invalid axes",
        7: f"{fl['valid_axes'] - fl['first_visit_per_patient']:,} repeat visits"}
ys = np.linspace(14, 1.2, len(steps))
for i, ((k, lab), y) in enumerate(zip(steps, ys)):
    bold = i == len(steps) - 1
    ax.text(3.4, y, f"{lab}\nn = {fl[k]:,}", ha="center", va="center", fontsize=8.5, fontweight="bold" if bold else "normal",
            bbox=dict(boxstyle="round,pad=0.4", fc="#eef3fb" if bold else "white", ec=BLUE if bold else "#555"))
    if i:
        ax.annotate("", xy=(3.4, y + 0.62), xytext=(3.4, ys[i - 1] - 0.62), arrowprops=dict(arrowstyle="->", color="#555"))
        ym = (y + ys[i - 1]) / 2
        ax.plot([3.4, 6.3], [ym, ym], color="#999", lw=0.8)
        ax.text(6.4, ym, excl[i], va="center", fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="#f6f6f6", ec="#bbb"))
ax.text(3.4, 0.25, f"30-day deaths: {fl['deaths_30d_first_visit']:,} ({100 * fl['deaths_30d_first_visit'] / fl['first_visit_per_patient']:.1f}%)", ha="center", fontsize=8.5)
fig.savefig(f"{F}/Figure1.pdf", bbox_inches="tight"); fig.savefig(f"{F}/Figure1.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Figure 2: (A) crude mortality, (B) spline
cm = pd.read_csv(f"{R}/crude_mortality_by_ecg.csv"); sp = pd.read_csv(f"{R}/rev_spline_rcs.csv") if os.path.exists(f"{R}/rev_spline_rcs.csv") else pd.read_csv(f"{R}/fig_spline_or.csv"); hi = pd.read_csv(f"{R}/fig_angle_histogram.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.05, 1]})
g = cm[cm.variable == "frontal QRS-T angle"]; lv = cm[cm.variable == "low voltage, limb leads"]
labs = [f"{l}°".replace("-", "–") for l in g.level] + ["No", "Yes"]; vals = list(g.mortality_pct.astype(float)) + list(lv.mortality_pct.astype(float))
ns = list(g.n) + list(lv.n); x = list(range(len(g))) + [len(g) + 0.8, len(g) + 1.8]
cols = [BLUE] * len(g) + [GREY, RED]
a.bar(x, vals, color=cols, width=0.72)
for xi, v, n in zip(x, vals, ns): a.text(xi, v + 0.6, f"{v:.1f}%", ha="center", fontsize=7.5); a.text(xi, 1, f"n={int(n):,}", ha="center", fontsize=6.3, color="white", rotation=90, va="bottom")
a.set_xticks(x, labs, fontsize=7, rotation=30, ha="right"); a.set_ylabel("30-day mortality (%)"); a.set_ylim(0, 30)
a.text(2, -6.8, "Frontal QRS-T angle", ha="center", fontsize=8); a.text(len(g) + 1.3, -5.6, "Low voltage\n(limb leads)", ha="center", fontsize=8, va="top")
a.set_title("A  Crude 30-day mortality", loc="left", fontsize=9.5, fontweight="bold")
for s in ["top", "right"]: a.spines[s].set_visible(False)
b2 = b.twinx(); b2.bar(hi.bin_start + 5, pd.to_numeric(hi.n, errors="coerce"), width=9, color="#e5e7eb", zorder=0); b2.set_yticks([]); b2.set_ylim(0, pd.to_numeric(hi.n, errors="coerce").max() * 4)
b.set_zorder(b2.get_zorder() + 1); b.patch.set_visible(False)
b.fill_between(sp.angle, sp.lo, sp.hi, color=BLUE, alpha=0.18, lw=0); b.plot(sp.angle, sp.OR_vs_20, color=BLUE, lw=2)
b.axhline(1, color="#555", lw=0.8, ls=":"); b.axvline(90, color=RED, lw=0.9, ls="--"); b.text(92, 1.95, "90°", color=RED, fontsize=7.5)
b.set_yscale("log"); b.set_yticks([0.8, 1, 1.25, 1.5, 2], ["0.8", "1.0", "1.25", "1.5", "2.0"]); b.set_ylim(0.75, 2.1); b.set_xlim(0, 180)
b.set_xlabel("Frontal QRS-T angle (°)"); b.set_ylabel("Adjusted odds ratio (reference 20°)")
b.set_title("B  Adjusted association with 30-day mortality", loc="left", fontsize=9.5, fontweight="bold")
for s in ["top", "right"]: b.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"{F}/Figure2.pdf"); fig.savefig(f"{F}/Figure2.png", dpi=300); plt.close(fig)

# Figure 3: forest plot for limb-lead low voltage
s = pd.read_csv(f"{R}/lv_subgroups_sensitivity.csv")
main = pd.read_csv(f"{R}/table2_associations.csv"); m = main[(main.exposure.str.startswith("Low QRS voltage, limb")) & (main.model == "adjusted")].iloc[0]
rows = [("Primary analysis (multiple imputation)", "", m.OR, m.lo, m.hi, "main")]
for _, r in s.iterrows():
    lab = r.subgroup.replace("Sensitivity: ", "").replace(">=", "≥"); lab = lab[0].upper() + lab[1:]
    rows.append((lab, f"{r.events}/{r.n}", r.OR, r.lo, r.hi, "sens" if r.subgroup.startswith("Sensitivity") else "sub"))
PINT = {}
if os.path.exists(f"{R}/rev_interactions.csv"):
    it = pd.read_csv(f"{R}/rev_interactions.csv"); it = it[it.exposure.str.startswith("Low QRS")]
    fp = lambda v: "<0.001" if v < 0.001 else f"{v:.2f}"
    key = {"QRS < 120 ms": "QRS", "Sinus/other rhythm": "Atrial", "Age < 65": "Age", "Shock (pressor or lactate ≥ 4)": "Shock", "Women": "Women"}
    for lab_, k in key.items():
        r_ = it[it.modifier.str.startswith(k)].iloc[0]; PINT[lab_] = f"{fp(r_.p_interaction_complete_case)} ({fp(r_.p_interaction_MI)})"
fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(rows) + 0.9)); y = np.arange(len(rows))[::-1]
for yi, (lab, ev, o, lo, hi_, sens) in zip(y, rows):
    c = {"main": "black", "sub": BLUE, "sens": GREY}[sens]
    ax.plot([lo, hi_], [yi, yi], color=c, lw=1.4); ax.plot(o, yi, "D" if sens == "main" else "s", color=c, ms=5)
    ax.text(-0.02, yi, lab, va="center", fontsize=7.8, transform=ax.get_yaxis_transform(), ha="right", fontweight="bold" if sens == "main" else "normal")
    ax.text(1.02, yi, f"{o:.2f} ({lo:.2f}–{hi_:.2f})", va="center", fontsize=7.5, transform=ax.get_yaxis_transform())
    if lab in PINT: ax.text(1.36, yi - 0.5, PINT[lab], va="center", fontsize=7.2, transform=ax.get_yaxis_transform())
ax.axvline(1, color="#555", lw=0.8, ls=":"); ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"]); ax.set_xlim(0.4, 4.5)
ax.set_yticks([]); ax.set_ylim(-0.8, len(rows) - 0.2); ax.set_xlabel("Adjusted odds ratio for 30-day mortality (log scale)")
for sp_ in ["top", "right", "left"]: ax.spines[sp_].set_visible(False)
ax.text(1.02, len(rows) - 0.3, "OR (95% CI)", fontsize=7.5, fontweight="bold", transform=ax.get_yaxis_transform())
if PINT: ax.text(1.36, len(rows) - 0.3, "P interaction", fontsize=7.5, fontweight="bold", transform=ax.get_yaxis_transform())
fig.subplots_adjust(left=0.36, right=0.68); fig.savefig(f"{F}/Figure3.pdf"); fig.savefig(f"{F}/Figure3.png", dpi=300); plt.close(fig)
print("figures written")
