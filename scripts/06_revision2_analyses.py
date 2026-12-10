"""Second-round review analyses for Paper 3 (December 2026).

Run on your own computer:   python 06_revision2_analyses.py work results
Writes ONLY aggregate tables to results/ (files start with "rev2_"); counts below 10 are shown as "<10".

  1. Delta AUC with DeLong 95% CI and P from the same method, for every comparison
  2. Triage + AF + QRS duration as the base model, with and without angle and low voltage
  3. How many imputed (and observed) values fall outside physiological ranges
  4. Bounded imputation as a sensitivity analysis: imputed values limited to physiological ranges,
     with and without setting implausible observed values to missing first
"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
SMALL = 10
rng = np.random.default_rng(2027)
cnt = lambda k: int(k) if k >= SMALL else "<10"
T0 = time.time()
say = lambda s: print(f"[{time.time() - T0:6.0f} s] {s}", flush=True)

d0 = pd.read_parquet(os.path.join(W, "cohort.parquet"))
for c in d0.columns:
    if str(d0[c].dtype) in ("boolean", "bool"):
        d0[c] = d0[c].fillna(False).astype(int)
d0["female"] = d0.female.astype(int)
for c in ["low_volt", "low_volt_any", "afib", "death30"]:
    d0[c] = d0[c].astype(int)
d0["fq10"], d0["age10"], d0["hr10"], d0["sbp10"], d0["qrsd10"] = d0.fqrst / 10, d0.age / 10, d0.hr / 10, d0.sbp / 10, d0.qrsd / 10
d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)

COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
TRIAGE = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity"]
COV = [c for c in COV if d[c].nunique(dropna=True) > 1]
IMP_COLS = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib", "fq10",
            "low_volt", "low_volt_any", "death30"]
# physiological ranges in model units (hr10 and sbp10 are per 10; temperature in °F as recorded in MIMIC-IV-ED)
RANGE = {"hr10": (2.0, 25.0), "rr_tri": (4, 60), "sbp10": (4.0, 26.0), "temp": (86.0, 109.4), "spo2": (50, 100), "acuity": (1, 5),
         "lactate_6h": (0.3, 30), "creat_6h": (0.1, 20), "qrsd10": (4.0, 25.0)}
R = {"n": len(d), "deaths30": int(d.death30.sum()), "ranges_model_units": RANGE}
f_ = lambda expo, cov: f"death30 ~ {expo} + " + " + ".join(cov)


def delong(y, s1, s2):
    y = np.asarray(y, bool); pos, neg = np.where(y)[0], np.where(~y)[0]

    def comps(s):
        X, Y = s[pos], s[neg]; m_, n_ = len(X), len(Y)
        r = stats.rankdata(np.r_[X, Y]); auc = (r[:m_].sum() - m_ * (m_ + 1) / 2) / (m_ * n_)
        return auc, (r[:m_] - stats.rankdata(X)) / n_, 1 - (r[m_:] - stats.rankdata(Y)) / m_
    a1, x1, y1 = comps(np.asarray(s1)); a2, x2, y2 = comps(np.asarray(s2))
    S10, S01 = np.cov(np.vstack([x1, x2])), np.cov(np.vstack([y1, y2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(pos) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(neg)
    se = np.sqrt(var); dlt = a2 - a1
    return a1, a2, dlt, dlt - 1.96 * se, dlt + 1.96 * se, float(2 * stats.norm.sf(abs(dlt) / se))


def calib(y, p):
    p = np.asarray(p, float); lp = np.log(p / (1 - p)); y = np.asarray(y)
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(citl), float(slope)


def validate(form, data, B=200):
    fit = smf.logit(form, data).fit(disp=0); y = data.death30.values
    app = roc_auc_score(y, fit.predict(data)); opt, ints, slopes = [], [], []
    for _ in range(B):
        b = data.iloc[rng.integers(0, len(data), len(data))]
        try:
            fb = smf.logit(form, b).fit(disp=0)
            opt.append(roc_auc_score(b.death30, fb.predict(b)) - roc_auc_score(y, fb.predict(data)))
            i_, s_ = calib(y, fb.predict(data).clip(1e-6, 1 - 1e-6)); ints.append(i_); slopes.append(s_)
        except Exception:
            pass
    return app - float(np.mean(opt)), float(np.mean(ints)), float(np.mean(slopes))


# ---------------------------------------------------------------- 1 and 2. DeLong CI and P for every comparison
say("1-2. discrimination with DeLong CI")
ECG2 = ["fq10", "low_volt"]
cc_full = d.dropna(subset=COV + ["fq10"]); cc_tri = d.dropna(subset=TRIAGE + ["fq10", "low_volt", "afib", "qrsd10"])
TRI_ECG = TRIAGE + ["afib", "qrsd10"]
comps = [("Full clinical model vs + angle and low voltage", COV, COV + ECG2, cc_full),
         ("Full clinical model vs + low voltage", COV, COV + ["low_volt"], cc_full),
         ("Triage model vs + angle and low voltage", TRIAGE, TRIAGE + ECG2, cc_tri),
         ("Triage + AF + QRS duration vs + angle and low voltage", TRI_ECG, TRI_ECG + ECG2, cc_tri),
         ("Triage model vs triage + AF + QRS duration + angle + low voltage", TRIAGE, TRI_ECG + ECG2, cc_tri)]
rows = []
for lab, c0, c1, data in comps:
    f0, f1 = "death30 ~ " + " + ".join(c0), "death30 ~ " + " + ".join(c1)
    p0 = smf.logit(f0, data).fit(disp=0).predict(data); p1 = smf.logit(f1, data).fit(disp=0).predict(data)
    a0, a1, dl, lo, hi, p = delong(data.death30, p0, p1)
    v0, v1 = validate(f0, data), validate(f1, data)
    rows.append({"comparison": lab, "n": cnt(len(data)), "events": cnt(int(data.death30.sum())), "auc_0": round(a0, 4), "auc_1": round(a1, 4),
                 "delta_auc": round(dl, 4), "delong_lo": round(lo, 4), "delong_hi": round(hi, 4), "p_delong": p,
                 "auc_0_corrected": round(v0[0], 4), "auc_1_corrected": round(v1[0], 4), "cal_intercept_0": round(v0[1], 3), "cal_slope_0": round(v0[2], 3),
                 "cal_intercept_1": round(v1[1], 3), "cal_slope_1": round(v1[2], 3)})
pd.DataFrame(rows).to_csv(os.path.join(O, "rev2_discrimination_delong.csv"), index=False)


# ---------------------------------------------------------------- 3 and 4. imputation range checks and bounded imputation
def impute(x, m=20, bounded=False, seed0=0):
    lo = [RANGE.get(c, (-np.inf, np.inf))[0] for c in IMP_COLS]; hi = [RANGE.get(c, (-np.inf, np.inf))[1] for c in IMP_COLS]
    out = []
    for i in range(m):
        kw = dict(min_value=lo, max_value=hi) if bounded else {}
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed0 + i, **kw)
        z = x.copy(); z[IMP_COLS] = imp.fit_transform(x[IMP_COLS]); out.append(z)
    return out


def rubin_or(fits, term):
    b = np.array([f.params[term] for f in fits]); v = np.array([f.bse[term] ** 2 for f in fits]); m = len(b)
    qbar, ubar, bvar = b.mean(), v.mean(), b.var(ddof=1)
    t = ubar + (1 + 1 / m) * bvar; df = (m - 1) * (1 + ubar / ((1 + 1 / m) * bvar)) ** 2 if bvar > 0 else 1e6
    se = np.sqrt(t); tc = stats.t.ppf(.975, df)
    return round(float(np.exp(qbar)), 3), round(float(np.exp(qbar - tc * se)), 3), round(float(np.exp(qbar + tc * se)), 3), float(2 * stats.t.sf(abs(qbar / se), df))


say("3. range checks in the original imputation")
imps = impute(d, 20)  # same settings and seeds as 02_analysis.py
rng_rows = []
for c, (lo, hi) in RANGE.items():
    miss = d[c].isna(); obs = d.loc[~miss, c]
    obs_out = int(((obs < lo) | (obs > hi)).sum())
    if miss.sum() == 0:
        rng_rows.append({"variable": c, "observed_n": cnt(len(obs)), "observed_outside_n": cnt(obs_out), "observed_outside_pct": round(100 * obs_out / len(obs), 2) if obs_out >= SMALL else "<10 values",
                         "imputed_n_per_set": 0}); continue
    iv = np.concatenate([z.loc[miss, c].values for z in imps])
    below, above = (iv < lo), (iv > hi)
    rng_rows.append({"variable": c, "observed_n": cnt(len(obs)), "observed_outside_n": cnt(obs_out), "observed_outside_pct": round(100 * obs_out / len(obs), 2) if obs_out >= SMALL else "<10 values",
                     "imputed_n_per_set": cnt(int(miss.sum())), "imputed_outside_pct": round(100 * (below | above).mean(), 2),
                     "imputed_below_pct": round(100 * below.mean(), 2), "imputed_above_pct": round(100 * above.mean(), 2),
                     "imputed_outside_pct_of_all_values": round(100 * (below | above).sum() / len(imps) / len(d), 2),
                     "imputed_min": round(float(iv.min()), 2) if miss.sum() >= SMALL else "<10", "imputed_max": round(float(iv.max()), 2) if miss.sum() >= SMALL else "<10"})
pd.DataFrame(rng_rows).to_csv(os.path.join(O, "rev2_imputation_ranges.csv"), index=False)

say("4. bounded imputation")
d_clean = d.copy()
for c, (lo, hi) in RANGE.items():
    d_clean.loc[(d_clean[c] < lo) | (d_clean[c] > hi), c] = np.nan
R["observed_set_missing_in_cleaned"] = {c: cnt(int(d_clean[c].isna().sum() - d[c].isna().sum())) for c in RANGE}
variants = [("Original imputation (primary)", imps), ("Bounded imputation", impute(d, 20, bounded=True)),
            ("Implausible observed values set to missing, then bounded imputation", impute(d_clean, 20, bounded=True))]
est = []
for vlab, ims in variants:
    for expo, elab in [("low_volt", "Low QRS voltage, limb leads"), ("fq10", "Angle per 10°"), ("low_volt_any", "Low QRS voltage, any statement")]:
        o, lo, hi, p = rubin_or([smf.logit(f_(expo, COV), z).fit(disp=0) for z in ims], expo)
        est.append({"imputation": vlab, "exposure": elab, "OR": o, "lo": lo, "hi": hi, "p": p})
    aucs = [(roc_auc_score(z.death30, smf.logit("death30 ~ " + " + ".join(COV), z).fit(disp=0).predict(z)),
             roc_auc_score(z.death30, smf.logit("death30 ~ " + " + ".join(COV + ECG2), z).fit(disp=0).predict(z))) for z in ims]
    a = np.array(aucs); est.append({"imputation": vlab, "exposure": "mean AUC full model, base / + angle and low voltage",
                                    "OR": round(float(a[:, 0].mean()), 4), "lo": round(float(a[:, 1].mean()), 4), "hi": None, "p": None})
pd.DataFrame(est).to_csv(os.path.join(O, "rev2_bounded_imputation.csv"), index=False)
json.dump(R, open(os.path.join(O, "rev2_key_results.json"), "w"), indent=1, default=str)
say("done. New files in the results folder start with rev2_")
