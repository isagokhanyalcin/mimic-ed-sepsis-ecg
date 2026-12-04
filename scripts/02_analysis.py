"""Paper 3 analyses. Reads work/cohort.parquet and writes ONLY aggregate tables to results/.

Run on your own computer:  python 02_analysis.py work results
Every count below 10 is shown as "<10" (MIMIC small-cell rule). Check the results folder before sharing it.
"""
import json, os, sys, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
SMALL, rng = 10, np.random.default_rng(2026)
d0 = pd.read_parquet(os.path.join(W, "cohort.parquet"))
d = d0[d0.visit_rank == 1].copy()
R = {"n": len(d), "deaths30": int(d.death30.sum())}

# PTB-XL+ age- and sex-specific 97.5th percentiles of the frontal angle (GE 12SL, Paper 1, Table 5)
LIM = {("18-29", 0): 57.0, ("18-29", 1): 60.0, ("30-39", 0): 59.0, ("30-39", 1): 55.6, ("40-49", 0): 61.0, ("40-49", 1): 57.4,
       ("50-59", 0): 65.9, ("50-59", 1): 59.8, ("60-69", 0): 68.0, ("60-69", 1): 73.0, ("70-79", 0): 76.4, ("70-79", 1): 77.8,
       (">=80", 0): 76.8, (">=80", 1): 84.7}
agegrp = lambda a: ">=80" if a >= 80 else f"{int(a // 10 * 10)}-{int(a // 10 * 10 + 9)}" if a >= 30 else "18-29"


def prep(x):
    x = x.copy()
    for c in x.columns:  # nullable booleans from DuckDB (NULL = criterion not met / no measurement)
        if str(x[c].dtype) in ("boolean", "bool"):
            x[c] = x[c].fillna(False).astype(int)
    x["female"] = x.female.astype(int)
    for c in ["low_volt", "low_volt_any", "afib", "bbb", "death30", "death_hosp", "icu48", "pressor48", "sepsis_icd"]:
        x[c] = x[c].astype(int)
    x["fq10"] = x.fqrst / 10
    x["fq_cat"] = pd.cut(x.fqrst, [-0.1, 45, 90, 180.1], labels=["<=45", "45-90", ">90"])
    x["fq_gt90"] = (x.fqrst > 90).astype(int)
    x["fq_gt_ref"] = (x.fqrst > [LIM[(agegrp(a), f)] for a, f in zip(x.age, x.female)]).astype(int)
    x["age10"], x["hr10"], x["sbp10"] = x.age / 10, x.hr / 10, x.sbp / 10
    x["qrsd10"] = x.qrsd / 10
    return x


d = prep(d)
COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
dropped = [c for c in COV if d[c].nunique(dropna=True) < 2]
COV = [c for c in COV if c not in dropped]
R["covariates_dropped_constant"] = dropped
cnt = lambda k: int(k) if k >= SMALL else "<10"


def pct(s):
    k = int(s.sum()); return f"{cnt(k)} ({100 * s.mean():.1f})" if k >= SMALL else "<10"


# ---------------------------------------------------------------- Table 1
def desc(x):
    out = {"n": cnt(len(x)), "age, median (IQR)": f"{x.age.median():.0f} ({x.age.quantile(.25):.0f}-{x.age.quantile(.75):.0f})",
           "women, n (%)": pct(x.female)}
    for c, lab in [("hr", "triage heart rate"), ("rr_tri", "triage respiratory rate"), ("sbp", "triage systolic BP"), ("temp", "triage temperature"),
                   ("spo2", "triage SpO2"), ("lactate_6h", "lactate, first 6 h"), ("creat_6h", "creatinine, first 6 h"), ("cci", "Charlson index"),
                   ("fqrst", "frontal QRS-T angle"), ("qrsd", "QRS duration"), ("ecg_min_from_arrival", "minutes from arrival to ECG")]:
        v = x[c].dropna(); out[f"{lab}, median (IQR)"] = f"{v.median():.1f} ({v.quantile(.25):.1f}-{v.quantile(.75):.1f})" if len(v) >= SMALL else "<10"
        out[f"{lab}, missing %"] = f"{100 * x[c].isna().mean():.1f}"
    for c, lab in [("low_volt", "low QRS voltage, limb leads"), ("low_volt_any", "low QRS voltage, any statement"), ("afib", "AF/flutter"), ("bbb", "bundle branch block"), ("od_lactate", "lactate >= 2"),
                   ("od_sbp", "SBP < 90"), ("od_pressor", "vasopressor"), ("od_vent", "invasive ventilation"), ("od_creat", "creatinine >= 2"),
                   ("od_bili", "bilirubin >= 2"), ("od_plt", "platelets < 100"), ("fq_gt90", "angle > 90"), ("fq_gt_ref", "angle > PTB-XL+ limit"),
                   ("icu48", "ICU within 48 h"), ("pressor48", "vasopressor within 48 h"), ("death_hosp", "in-hospital death"), ("death30", "30-day death")]:
        out[f"{lab}, n (%)"] = pct(x[c].fillna(0).astype(int))
    return out


T1 = pd.DataFrame({"All": desc(d), "Survived 30 d": desc(d[d.death30 == 0]), "Died within 30 d": desc(d[d.death30 == 1]),
                   "Angle <=45": desc(d[d.fq_cat == "<=45"]), "Angle 45-90": desc(d[d.fq_cat == "45-90"]), "Angle >90": desc(d[d.fq_cat == ">90"])})
T1.to_csv(os.path.join(O, "table1_characteristics.csv"))

# ---------------------------------------------------------------- multiple imputation + Rubin's rules
IMP_COLS = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib", "fq10",
            "low_volt", "low_volt_any", "death30"]


def impute(x, m=20):
    out = []
    for i in range(m):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=i)
        z = x.copy(); z[IMP_COLS] = imp.fit_transform(x[IMP_COLS]); out.append(z)
    return out


def pool(fits, term):
    b = np.array([f.params[term] for f in fits]); v = np.array([f.bse[term] ** 2 for f in fits]); m = len(b)
    qbar, ubar, bvar = b.mean(), v.mean(), b.var(ddof=1)
    t = ubar + (1 + 1 / m) * bvar; dfree = (m - 1) * (1 + ubar / ((1 + 1 / m) * bvar)) ** 2 if bvar > 0 else 1e6
    se = np.sqrt(t); p = 2 * stats.t.sf(abs(qbar / se), dfree)
    return np.exp(qbar), np.exp(qbar - stats.t.ppf(.975, dfree) * se), np.exp(qbar + stats.t.ppf(.975, dfree) * se), p


imps = impute(d)
rows = []
for expo, lab in [("fq10", "Angle per 10°"), ("fq_gt90", "Angle > 90°"), ("fq_gt_ref", "Angle above PTB-XL+ age/sex limit"),
                  ("low_volt", "Low QRS voltage, limb leads"), ("low_volt_any", "Low QRS voltage, any statement")]:
    for adj in ["unadjusted", "adjusted"]:
        form = f"death30 ~ {expo}" + (" + " + " + ".join(COV) if adj == "adjusted" else "")
        fits = []
        for z in imps:
            z = z.copy(); z["fq_gt90"] = (z.fq10 > 9).astype(int)
            z["fq_gt_ref"] = (z.fq10 * 10 > [LIM[(agegrp(a * 10), round(f))] for a, f in zip(z.age10, z.female)]).astype(int)
            fits.append(smf.logit(form, z).fit(disp=0))
        orr, lo, hi, p = pool(fits, expo)
        rows.append({"exposure": lab, "model": adj, "OR": round(orr, 2), "lo": round(lo, 2), "hi": round(hi, 2), "p": p})
cat_fits = [smf.logit("death30 ~ C(fq_cat, Treatment('<=45')) + " + " + ".join(COV),
                      z.assign(fq_cat=pd.cut(z.fq10 * 10, [-0.1, 45, 90, 180.1], labels=["<=45", "45-90", ">90"]))).fit(disp=0) for z in imps]
for lv in ["45-90", ">90"]:
    term = f"C(fq_cat, Treatment('<=45'))[T.{lv}]"; orr, lo, hi, p = pool(cat_fits, term)
    rows.append({"exposure": f"Angle {lv} vs <=45", "model": "adjusted", "OR": round(orr, 2), "lo": round(lo, 2), "hi": round(hi, 2), "p": p})
T2 = pd.DataFrame(rows); T2.to_csv(os.path.join(O, "table2_associations.csv"), index=False)
full = [smf.logit("death30 ~ fq10 + low_volt + " + " + ".join(COV), z).fit(disp=0) for z in imps]
T2b = pd.DataFrame([dict(zip(["OR", "lo", "hi", "p"], pool(full, t)), term=t) for t in full[0].params.index if t != "Intercept"])
T2b.round(3).to_csv(os.path.join(O, "table2b_full_model.csv"), index=False)

# spline curve (first imputation used for the shape; aggregate grid only)
z = imps[0]
from patsy import dmatrices, build_design_matrices
yy, XX = dmatrices("death30 ~ cr(fq10, df=4, constraints='center') + " + " + ".join(COV), z, return_type="dataframe")
sp = sm.Logit(yy, XX).fit(disp=0)
grid = pd.DataFrame({"fq10": np.arange(0, 18.01, 0.5)})
for c in COV: grid[c] = z[c].median()
ref = grid.assign(fq10=2.0)  # 20° as reference
X = XX.design_info
G = np.asarray(build_design_matrices([X], grid)[0]); Gr = np.asarray(build_design_matrices([X], ref)[0])
lp = (G - Gr) @ sp.params.values; se = np.sqrt(np.einsum("ij,jk,ik->i", G - Gr, sp.cov_params().values, G - Gr))
pd.DataFrame({"angle": grid.fq10 * 10, "OR_vs_20": np.exp(lp), "lo": np.exp(lp - 1.96 * se), "hi": np.exp(lp + 1.96 * se)}).round(3).to_csv(
    os.path.join(O, "fig_spline_or.csv"), index=False)
hist = np.histogram(d.fqrst.dropna(), bins=np.arange(0, 181, 10))[0]
pd.DataFrame({"bin_start": np.arange(0, 180, 10), "n": [cnt(h) for h in hist]}).to_csv(os.path.join(O, "fig_angle_histogram.csv"), index=False)


# ---------------------------------------------------------------- discrimination and added value (complete cases)
def delong(y, s1, s2):
    y = np.asarray(y, bool); pos, neg = np.where(y)[0], np.where(~y)[0]

    def comps(s):
        X, Y = s[pos], s[neg]; m_, n_ = len(X), len(Y)
        r = stats.rankdata(np.r_[X, Y]); auc = (r[:m_].sum() - m_ * (m_ + 1) / 2) / (m_ * n_)
        v10 = (r[:m_] - stats.rankdata(X)) / n_; v01 = 1 - (r[m_:] - stats.rankdata(Y)) / m_
        return auc, v10, v01
    a1, x1, y1 = comps(np.asarray(s1)); a2, x2, y2 = comps(np.asarray(s2))
    S10, S01 = np.cov(np.vstack([x1, x2])), np.cov(np.vstack([y1, y2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(pos) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(neg)
    return a1, a2, 2 * stats.norm.sf(abs(a2 - a1) / np.sqrt(var))


cc = d.dropna(subset=COV + ["fq10"]).copy()
base = smf.logit("death30 ~ " + " + ".join(COV), cc).fit(disp=0)
plus = smf.logit("death30 ~ fq10 + low_volt + " + " + ".join(COV), cc).fit(disp=0)
a0, a1, p = delong(cc.death30, base.predict(cc), plus.predict(cc))


def optimism(form, data, B=200):
    """Bootstrap optimism correction (Harrell): returns corrected AUC and calibration slope."""
    fit = smf.logit(form, data).fit(disp=0); app = roc_auc_score(data.death30, fit.predict(data)); opt, slopes = [], []
    for _ in range(B):
        b = data.iloc[rng.integers(0, len(data), len(data))]
        try:
            fb = smf.logit(form, b).fit(disp=0)
            opt.append(roc_auc_score(b.death30, fb.predict(b)) - roc_auc_score(data.death30, fb.predict(data)))
            p_ = fb.predict(data).clip(1e-6, 1 - 1e-6)
            slopes.append(sm.Logit(data.death30.values, sm.add_constant(np.log(p_ / (1 - p_)).values)).fit(disp=0).params[1])
        except Exception:
            pass
    return {"auc": app - np.mean(opt), "calibration_slope": float(np.mean(slopes)), "B_ok": len(opt)}


R["discrimination"] = {"n_complete_case": len(cc), "events": int(cc.death30.sum()), "auc_base": a0, "auc_plus_ecg": a1, "p_delong": p,
                       "base_optimism_corrected": optimism("death30 ~ " + " + ".join(COV), cc),
                       "plus_ecg_optimism_corrected": optimism("death30 ~ fq10 + low_volt + " + " + ".join(COV), cc)}
nb = []
for thr in np.arange(0.05, 0.51, 0.05):
    for name, pr in [("base", base.predict(cc)), ("base+ECG", plus.predict(cc))]:
        tp, fp = ((pr >= thr) & (cc.death30 == 1)).sum(), ((pr >= thr) & (cc.death30 == 0)).sum()
        nb.append({"threshold": round(thr, 2), "model": name, "net_benefit": (tp - fp * thr / (1 - thr)) / len(cc)})
    nb.append({"threshold": round(thr, 2), "model": "treat all", "net_benefit": cc.death30.mean() - (1 - cc.death30.mean()) * thr / (1 - thr)})
pd.DataFrame(nb).round(4).to_csv(os.path.join(O, "fig_decision_curve.csv"), index=False)

# cut-off accuracy
acc = []
for c, lab in [("fq_gt90", "> 90°"), ("fq_gt_ref", "> PTB-XL+ age/sex limit")]:
    t = d[c] == 1; y = d.death30 == 1
    acc.append({"cut-off": lab, "positive, n": cnt(t.sum()), "sensitivity": round(100 * (t & y).sum() / y.sum(), 1),
                "specificity": round(100 * (~t & ~y).sum() / (~y).sum(), 1), "mortality if positive, %": round(100 * y[t].mean(), 1) if t.sum() >= SMALL else "<10",
                "mortality if negative, %": round(100 * y[~t].mean(), 1)})
pd.DataFrame(acc).to_csv(os.path.join(O, "table3_cutoffs.csv"), index=False)


# ---------------------------------------------------------------- secondary outcomes, subgroups, sensitivity
def adj_or(data, outcome="death30", expo="fq10", cov=COV, cluster=None):
    x = data.dropna(subset=cov + [expo, outcome])
    if x[outcome].sum() < SMALL or len(x) - x[outcome].sum() < SMALL:
        return {"n": cnt(len(x)), "events": "<10", "OR": None, "lo": None, "hi": None}
    m = smf.logit(f"{outcome} ~ {expo} + " + " + ".join(cov), x)
    f = m.fit(disp=0, cov_type="cluster", cov_kwds={"groups": x[cluster]}) if cluster else m.fit(disp=0)
    ci = f.conf_int().loc[expo]
    return {"n": cnt(len(x)), "events": cnt(x[outcome].sum()), "OR": round(np.exp(f.params[expo]), 2), "lo": round(np.exp(ci[0]), 2), "hi": round(np.exp(ci[1]), 2)}


sec = [dict(outcome=o, **adj_or(d, o)) for o in ["death30", "death_hosp", "icu48", "pressor48"]]
pd.DataFrame(sec).to_csv(os.path.join(O, "table4_secondary_outcomes.csv"), index=False)
cov_noaf = [c for c in COV if c != "afib"]; cov_noqrs = [c for c in COV if c != "qrsd10"]
sub = [("QRS < 120 ms", d[d.qrsd < 120], COV), ("QRS >= 120 ms", d[d.qrsd >= 120], COV),
       ("Sinus/other rhythm", d[d.afib == 0], cov_noaf), ("AF/flutter", d[d.afib == 1], cov_noaf),
       ("Age < 65", d[d.age < 65], COV), ("Age >= 65", d[d.age >= 65], COV),
       ("Shock (pressor or lactate >= 4)", d[(d.od_pressor == 1) | (d.lactate_6h >= 4)], COV),
       ("No shock", d[~((d.od_pressor == 1) | (d.lactate_6h >= 4))], COV)]
S = [dict(subgroup=s, **adj_or(x, cov=c)) for s, x, c in sub]
all_vis = prep(d0)
S += [dict(subgroup="Sensitivity: ICD sepsis codes", **adj_or(d[d.sepsis_icd == 1])),
      dict(subgroup="Sensitivity: ECG within 3 h", **adj_or(d[d.ecg_min_from_arrival <= 180])),
      dict(subgroup="Sensitivity: no bundle branch block", **adj_or(d[d.bbb == 0])),
      dict(subgroup="Sensitivity: all visits, cluster-robust", **adj_or(all_vis, cluster="subject_id")),
      dict(subgroup="Sensitivity: complete cases", **adj_or(d))]
pd.DataFrame(S).to_csv(os.path.join(O, "table5_subgroups_sensitivity.csv"), index=False)

R["flow_from_cohort_file"] = {"visits": len(d0), "patients": int(d0.subject_id.nunique())}
json.dump(R, open(os.path.join(O, "key_results.json"), "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
