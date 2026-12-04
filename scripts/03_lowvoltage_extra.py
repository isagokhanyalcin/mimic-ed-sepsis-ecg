"""Additional aggregate analyses for low QRS voltage and crude mortality by ECG group.

Run on your own computer:  python 03_lowvoltage_extra.py work results
Writes aggregate tables only; counts below 10 are shown as "<10".
"""
import os, sys, json, warnings
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W, O = sys.argv[1], sys.argv[2]
SMALL = 10
cnt = lambda k: int(k) if k >= SMALL else "<10"

d0 = pd.read_parquet(os.path.join(W, "cohort.parquet"))
for c in d0.columns:
    if str(d0[c].dtype) in ("boolean", "bool"):
        d0[c] = d0[c].fillna(False).astype(int)
d0["female"] = d0.female.astype(int)
d0["fq10"], d0["age10"], d0["hr10"], d0["sbp10"], d0["qrsd10"] = d0.fqrst / 10, d0.age / 10, d0.hr / 10, d0.sbp / 10, d0.qrsd / 10
d = d0[d0.visit_rank == 1].copy()
COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]


def adj_or(data, outcome="death30", expo="low_volt", cov=COV, cluster=None):
    x = data.dropna(subset=cov + [expo, outcome])
    ev = int(x[outcome].sum()); ex = int(x[expo].sum())
    if ev < SMALL or ex < SMALL or len(x) - ev < SMALL:
        return {"n": cnt(len(x)), "events": cnt(ev), "exposed": cnt(ex), "OR": None, "lo": None, "hi": None}
    cov = [c for c in cov if x[c].nunique() > 1]
    m = smf.logit(f"{outcome} ~ {expo} + " + " + ".join(cov), x)
    try:
        f = m.fit(disp=0, cov_type="cluster", cov_kwds={"groups": x[cluster]}) if cluster else m.fit(disp=0)
    except Exception as e:
        return {"n": cnt(len(x)), "events": cnt(ev), "exposed": cnt(ex), "OR": None, "lo": None, "hi": None, "note": f"fit failed: {type(e).__name__}"}
    ci = f.conf_int().loc[expo]
    return {"n": cnt(len(x)), "events": cnt(ev), "exposed": cnt(ex), "OR": round(np.exp(f.params[expo]), 2),
            "lo": round(np.exp(ci[0]), 2), "hi": round(np.exp(ci[1]), 2)}


# secondary outcomes for low voltage (both definitions)
rows = []
for expo in ["low_volt", "low_volt_any"]:
    for o in ["death30", "death_hosp", "icu48", "pressor48"]:
        rows.append(dict(exposure=expo, outcome=o, **adj_or(d, o, expo)))
pd.DataFrame(rows).to_csv(os.path.join(O, "lv_secondary_outcomes.csv"), index=False)

# subgroups and sensitivity for limb-lead low voltage
cov_noaf = [c for c in COV if c != "afib"]
sub = [("QRS < 120 ms", d[d.qrsd < 120], COV), ("QRS >= 120 ms", d[d.qrsd >= 120], COV),
       ("Sinus/other rhythm", d[d.afib == 0], cov_noaf), ("AF/flutter", d[d.afib == 1], cov_noaf),
       ("Age < 65", d[d.age < 65], COV), ("Age >= 65", d[d.age >= 65], COV),
       ("Shock (pressor or lactate >= 4)", d[(d.od_pressor == 1) | (d.lactate_6h >= 4)], COV),
       ("No shock", d[~((d.od_pressor == 1) | (d.lactate_6h >= 4))], COV),
       ("Women", d[d.female == 1], [c for c in COV if c != "female"]), ("Men", d[d.female == 0], [c for c in COV if c != "female"])]
S = [dict(subgroup=s, **adj_or(x, cov=c)) for s, x, c in sub]
S += [dict(subgroup="Sensitivity: ICD sepsis codes", **adj_or(d[d.sepsis_icd == 1])),
      dict(subgroup="Sensitivity: ECG within 3 h", **adj_or(d[d.ecg_min_from_arrival <= 180])),
      dict(subgroup="Sensitivity: no bundle branch block", **adj_or(d[d.bbb == 0])),
      dict(subgroup="Sensitivity: adjusted also for frontal QRS-T angle", **adj_or(d, cov=COV + ["fq10"])),
      dict(subgroup="Sensitivity: adjusted also for heart rate on ECG", **adj_or(d, cov=COV + ["hr_ecg"])),
      dict(subgroup="Sensitivity: all visits, cluster-robust", **adj_or(d0, cluster="subject_id"))]
pd.DataFrame(S).to_csv(os.path.join(O, "lv_subgroups_sensitivity.csv"), index=False)

# crude 30-day mortality by ECG group (for a figure)
d["angle_group"] = pd.cut(d.fqrst, [-0.1, 45, 90, 135, 150, 180.1], labels=["0-45", "45-90", "90-135", "135-150", "150-180"])
crude = []
for col, lab in [("angle_group", "frontal QRS-T angle"), ("low_volt", "low voltage, limb leads"), ("low_volt_any", "low voltage, any")]:
    for k, g in d.groupby(col, observed=True):
        crude.append({"variable": lab, "level": str(k), "n": cnt(len(g)), "deaths": cnt(g.death30.sum()),
                      "mortality_pct": round(100 * g.death30.mean(), 1) if g.death30.sum() >= SMALL and len(g) - g.death30.sum() >= SMALL else "<10"})
wide = (d.fqrst > 90).astype(int)
for lv in [0, 1]:
    for w in [0, 1]:
        g = d[(d.low_volt == lv) & (wide == w)]
        crude.append({"variable": "joint", "level": f"low voltage={lv}, angle>90={w}", "n": cnt(len(g)), "deaths": cnt(g.death30.sum()),
                      "mortality_pct": round(100 * g.death30.mean(), 1) if g.death30.sum() >= SMALL and len(g) - g.death30.sum() >= SMALL else "<10"})
pd.DataFrame(crude).to_csv(os.path.join(O, "crude_mortality_by_ecg.csv"), index=False)

# characteristics by limb-lead low voltage
def med(s): s = s.dropna(); return f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})"
def pct(s): k = int(s.sum()); return f"{k} ({100 * s.mean():.1f})" if k >= SMALL else "<10"
T = {}
for lv, g in d.groupby("low_volt"):
    T["Low voltage" if lv else "No low voltage"] = {"n": cnt(len(g)), "age": med(g.age), "women": pct(g.female), "Charlson": med(g.cci),
        "lactate": med(g.lactate_6h), "triage SBP": med(g.sbp), "heart rate on ECG": med(g.hr_ecg), "QRS duration": med(g.qrsd),
        "frontal QRS-T angle": med(g.fqrst), "AF/flutter": pct(g.afib), "vasopressor (sepsis window)": pct(g.od_pressor),
        "invasive ventilation (sepsis window)": pct(g.od_vent), "ICU within 48 h": pct(g.icu48), "30-day death": pct(g.death30)}
pd.DataFrame(T).to_csv(os.path.join(O, "lv_characteristics.csv"))

# discrimination: base vs base + low voltage (complete cases)
COV = [c for c in COV if d[c].nunique() > 1]
cc = d.dropna(subset=COV)
b = smf.logit("death30 ~ " + " + ".join(COV), cc).fit(disp=0)
p = smf.logit("death30 ~ low_volt + " + " + ".join(COV), cc).fit(disp=0)
from scipy import stats


def delong(y, s1, s2):
    y = np.asarray(y, bool); pos, neg = np.where(y)[0], np.where(~y)[0]

    def comps(s):
        X, Y = s[pos], s[neg]; m_, n_ = len(X), len(Y)
        r = stats.rankdata(np.r_[X, Y])
        return (r[:m_].sum() - m_ * (m_ + 1) / 2) / (m_ * n_), (r[:m_] - stats.rankdata(X)) / n_, 1 - (r[m_:] - stats.rankdata(Y)) / m_
    a1, x1, y1 = comps(np.asarray(s1)); a2, x2, y2 = comps(np.asarray(s2))
    S10, S01 = np.cov(np.vstack([x1, x2])), np.cov(np.vstack([y1, y2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(pos) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(neg)
    return 2 * stats.norm.sf(abs(a2 - a1) / np.sqrt(var))


res = {"n_complete_case": len(cc), "auc_base": roc_auc_score(cc.death30, b.predict(cc)), "auc_plus_lowvolt": roc_auc_score(cc.death30, p.predict(cc)),
       "p_delong": delong(cc.death30, b.predict(cc), p.predict(cc)),
       "agreement_lowvolt_any_vs_limb": {"limb_positive": cnt(d.low_volt.sum()), "any_positive": cnt(d.low_volt_any.sum())},
       "missing_any_covariate_pct": round(100 * d[COV].isna().any(axis=1).mean(), 1)}
json.dump(res, open(os.path.join(O, "lv_key_results.json"), "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
