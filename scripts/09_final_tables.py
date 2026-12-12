#!/usr/bin/env python3
"""Final tables for the AJEM version of Paper 3 (December 2026).

Run on your own computer:  python scripts/09_final_tables.py work results/final
Writes ONLY aggregate tables; counts below 10 are shown as "<10". Row-level data stay in work/.

Primary analysis = implausible observed values set to missing, then imputation bounded to physiological ranges
(20 imputations, same ranges and seeds as 06_revision2_analyses.py).

  F1_main_associations.csv   unadjusted, triage-adjusted and fully adjusted ORs for every exposure (bounded MI)
  F2_absolute_risks.csv      standardized 30-day risks and risk differences (g-computation, bootstrap CI)
  F3_sepsis_criteria.csv     how patients met the organ-dysfunction criterion (incl. lactate only)
  F4_timing.csv              ECG time relative to ED arrival and to sepsis time zero
"""
import os, sys, time, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

warnings.filterwarnings("ignore")
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
SMALL, M, B = 10, 20, 200
cnt = lambda k: int(k) if k >= SMALL else "<10"
T0 = time.time()
say = lambda s: print(f"[{time.time() - T0:6.0f} s] {s}", flush=True)

LIM = {("18-29", 0): 57.0, ("18-29", 1): 60.0, ("30-39", 0): 59.0, ("30-39", 1): 55.6, ("40-49", 0): 61.0, ("40-49", 1): 57.4,
       ("50-59", 0): 65.9, ("50-59", 1): 59.8, ("60-69", 0): 68.0, ("60-69", 1): 73.0, ("70-79", 0): 76.4, ("70-79", 1): 77.8,
       (">=80", 0): 76.8, (">=80", 1): 84.7}
agegrp = lambda a: ">=80" if a >= 80 else f"{int(a // 10 * 10)}-{int(a // 10 * 10 + 9)}" if a >= 30 else "18-29"

d0 = pd.read_parquet(os.path.join(W, "cohort.parquet"))
d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)
for c in d.columns:
    if str(d[c].dtype) in ("boolean", "bool"):
        d[c] = d[c].fillna(False).astype(int)
for c in ["female", "low_volt", "low_volt_any", "afib", "death30"]:
    d[c] = d[c].astype(int)
d["fq10"], d["age10"], d["hr10"], d["sbp10"], d["qrsd10"] = d.fqrst / 10, d.age / 10, d.hr / 10, d.sbp / 10, d.qrsd / 10
d["fq_gt90"] = (d.fqrst > 90).astype(int)
d["fq_gt_ref"] = (d.fqrst > [LIM[(agegrp(a), int(f))] for a, f in zip(d.age, d.female)]).astype(int)
d["fq_4590"] = ((d.fqrst > 45) & (d.fqrst <= 90)).astype(int)

COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
TRIAGE = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity"]
RANGE = {"hr10": (2.0, 25.0), "rr_tri": (4, 60), "sbp10": (4.0, 26.0), "temp": (86.0, 109.4), "spo2": (50, 100), "acuity": (1, 5),
         "lactate_6h": (0.3, 30), "creat_6h": (0.1, 20), "qrsd10": (4.0, 25.0)}
IMP_COLS = COV + ["fq10", "low_volt", "low_volt_any", "death30"]
for c, (lo, hi) in RANGE.items():
    d.loc[(d[c] < lo) | (d[c] > hi), c] = np.nan


def impute(x, m, seed0):
    lo = [RANGE.get(c, (-np.inf, np.inf))[0] for c in IMP_COLS]; hi = [RANGE.get(c, (-np.inf, np.inf))[1] for c in IMP_COLS]
    out = []
    for i in range(m):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed0 + i, min_value=lo, max_value=hi)
        z = x.copy(); z[IMP_COLS] = imp.fit_transform(x[IMP_COLS]); out.append(z)
    return out


def rubin(fits, term):
    b = np.array([f.params[term] for f in fits]); v = np.array([f.bse[term] ** 2 for f in fits]); m = len(b)
    qbar, ubar, bvar = b.mean(), v.mean(), b.var(ddof=1)
    t = ubar + (1 + 1 / m) * bvar; df = (m - 1) * (1 + ubar / ((1 + 1 / m) * bvar)) ** 2 if bvar > 0 else 1e6
    se = np.sqrt(t); tc = stats.t.ppf(.975, df)
    return round(float(np.exp(qbar)), 2), round(float(np.exp(qbar - tc * se)), 2), round(float(np.exp(qbar + tc * se)), 2), float(2 * stats.t.sf(abs(qbar / se), df))


say("imputation (20 sets, bounded, implausible values cleaned)")
imps = impute(d, M, 0)

# ---------------------------------------------------------------- F1 associations
EXPO = [("fq10", "Angle per 10°"), ("fq_gt90", "Angle > 90°"), ("fq_gt_ref", "Angle above PTB-XL+ age/sex limit"),
        ("fq_4590 + fq_gt90", "Angle categories (ref <= 45°)"), ("low_volt", "Low voltage, limb-lead statement"),
        ("low_volt_any", "Low voltage, any statement"), ("fq10 + low_volt", "Joint model: angle per 10° and limb-lead low voltage")]
rows = []
say("F1 associations")
for term, lab in EXPO:
    terms = term.split(" + ")
    unadj = smf.logit("death30 ~ " + term, d).fit(disp=0)
    for t in terms:
        rows.append({"exposure": lab, "term": t, "model": "unadjusted (observed data)", "n": cnt(len(d)),
                     "OR": round(float(np.exp(unadj.params[t])), 2), "lo": round(float(np.exp(unadj.conf_int().loc[t, 0])), 2),
                     "hi": round(float(np.exp(unadj.conf_int().loc[t, 1])), 2), "p": float(unadj.pvalues[t])})
    for mlab, cov in [("triage-adjusted (MI)", TRIAGE), ("fully adjusted (MI)", COV)]:
        fits = [smf.logit(f"death30 ~ {term} + " + " + ".join(cov), z).fit(disp=0) for z in imps]
        for t in terms:
            o, lo, hi, p = rubin(fits, t)
            rows.append({"exposure": lab, "term": t, "model": mlab, "n": cnt(len(d)), "OR": o, "lo": lo, "hi": hi, "p": p})
pd.DataFrame(rows).to_csv(os.path.join(O, "F1_main_associations.csv"), index=False)

# ---------------------------------------------------------------- F2 standardized absolute risks (g-computation)
say("F2 standardized risks: point estimates")


def std_risk(z, expo):
    fit = smf.logit(f"death30 ~ {expo} + " + " + ".join(COV), z).fit(disp=0)
    z1, z0 = z.copy(), z.copy(); z1[expo], z0[expo] = 1, 0
    return float(fit.predict(z1).mean()), float(fit.predict(z0).mean())


rows = []
for expo, lab in [("low_volt", "Low voltage, limb-lead statement"), ("fq_gt90", "Angle > 90°")]:
    pts = np.array([std_risk(z, expo) for z in imps]); r1, r0 = pts.mean(0)
    rng = np.random.default_rng(2028); boots = []
    say(f"F2 bootstrap for {expo} ({B} resamples, one bounded imputation each)")
    for b in range(B):
        idx = rng.integers(0, len(d), len(d))
        zb = impute(d.iloc[idx].reset_index(drop=True), 1, 1000 + b)[0]
        boots.append(std_risk(zb, expo))
    bt = np.array(boots); rd = bt[:, 0] - bt[:, 1]; rr = bt[:, 0] / bt[:, 1]
    q = lambda a: np.percentile(a, [2.5, 97.5])
    rows.append({"exposure": lab, "n": cnt(len(d)), "crude_risk_exposed_pct": round(100 * d.loc[d[expo] == 1, "death30"].mean(), 1),
                 "crude_risk_unexposed_pct": round(100 * d.loc[d[expo] == 0, "death30"].mean(), 1),
                 "std_risk_exposed_pct": round(100 * r1, 1), "std_risk_exposed_ci": "-".join(f"{100 * v:.1f}" for v in q(bt[:, 0])),
                 "std_risk_unexposed_pct": round(100 * r0, 1), "std_risk_unexposed_ci": "-".join(f"{100 * v:.1f}" for v in q(bt[:, 1])),
                 "risk_difference_pct": round(100 * (r1 - r0), 1), "rd_ci": "-".join(f"{100 * v:.1f}" for v in q(rd)),
                 "risk_ratio": round(r1 / r0, 2), "rr_ci": "-".join(f"{v:.2f}" for v in q(rr))})
pd.DataFrame(rows).to_csv(os.path.join(O, "F2_absolute_risks.csv"), index=False)

# ---------------------------------------------------------------- F3 organ-dysfunction criteria
say("F3 sepsis criteria")
OD = [c for c in ["od_lactate", "od_sbp", "od_pressor", "od_creat", "od_bili", "od_plt", "od_vent"] if c in d.columns]
odm = d[OD].fillna(0).astype(int)
rows = [{"criterion": c, "n": cnt(int(odm[c].sum())), "pct": round(100 * odm[c].mean(), 1)} for c in OD]
n_crit = odm.sum(1)
only_lac = (odm["od_lactate"] == 1) & (n_crit == 1) if "od_lactate" in odm else pd.Series(False, index=d.index)
rows += [{"criterion": "lactate >= 2 mmol/L as the only criterion", "n": cnt(int(only_lac.sum())), "pct": round(100 * only_lac.mean(), 1)},
         {"criterion": "one criterion only", "n": cnt(int((n_crit == 1).sum())), "pct": round(100 * (n_crit == 1).mean(), 1)},
         {"criterion": "two or more criteria", "n": cnt(int((n_crit >= 2).sum())), "pct": round(100 * (n_crit >= 2).mean(), 1)}]
fits = [smf.logit("death30 ~ low_volt + " + " + ".join(COV), z[~only_lac.values]).fit(disp=0) for z in imps]
o, lo, hi, p = rubin(fits, "low_volt")
rows.append({"criterion": "Low-voltage OR excluding lactate-only patients (MI)", "n": cnt(int((~only_lac).sum())), "pct": f"{o} ({lo}-{hi})"})
fits = [smf.logit("death30 ~ fq10 + " + " + ".join(COV), z[~only_lac.values]).fit(disp=0) for z in imps]
o, lo, hi, p = rubin(fits, "fq10")
rows.append({"criterion": "Angle per 10° OR excluding lactate-only patients (MI)", "n": cnt(int((~only_lac).sum())), "pct": f"{o} ({lo}-{hi})"})
pd.DataFrame(rows, dtype=object).to_csv(os.path.join(O, "F3_sepsis_criteria.csv"), index=False)

# ---------------------------------------------------------------- F4 timing
say("F4 timing")
rows = []
if "ecg_min_from_arrival" in d:
    s = d.ecg_min_from_arrival.dropna()
    rows.append({"measure": "ECG minutes after ED arrival", "n": cnt(len(s)), "median": round(s.median(), 0),
                 "q1": round(s.quantile(.25), 0), "q3": round(s.quantile(.75), 0), "p90": round(s.quantile(.9), 0)})
if "ecg_time" in d and "t0" in d:
    s = ((pd.to_datetime(d.ecg_time) - pd.to_datetime(d.t0)).dt.total_seconds() / 60).dropna()
    rows.append({"measure": "ECG minutes relative to sepsis time zero (negative = before)", "n": cnt(len(s)), "median": round(s.median(), 0),
                 "q1": round(s.quantile(.25), 0), "q3": round(s.quantile(.75), 0), "p90": round(s.quantile(.9), 0)})
    k = int((s < 0).sum())
    rows.append({"measure": "ECG recorded before sepsis time zero, n (%)", "n": cnt(k), "median": round(100 * k / len(s), 1), "q1": "", "q3": "", "p90": ""})
pd.DataFrame(rows, dtype=object).to_csv(os.path.join(O, "F4_timing.csv"), index=False)
say(f"done. Files in {O}")
