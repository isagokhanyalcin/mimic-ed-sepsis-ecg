"""Additional analyses requested in the internal review of Paper 3 (December 2026).

Run on your own computer after 01-03:   python 05_revision_analyses.py work results
Reads work/cohort.parquet and writes ONLY aggregate tables to results/ (files start with "rev_").
Every count below 10 is shown as "<10" (MIMIC small-cell rule). Check the results folder before sharing it.

What it adds
  1. P for interaction for every subgroup in Table S6/S8 (complete cases, as in the forest plot) and pooled over the imputations
  2. Restricted cubic spline (4 knots) for the angle: P overall and P for non-linearity, pooled over the imputations, and the curve
  3. Discrimination: delta AUC with bootstrap 95% CI, calibration intercept and slope for each model, and AUC in every imputed data set
  4. Triage-only model (what is known when the ECG is recorded) with and without the ECG markers
  5. Cox model for death within 30 days (hazard ratios), pooled over the imputations
  6. 50 imputations instead of 20 for the two main estimates
  7. Imputation diagnostics: observed vs imputed values for each variable with missing data
  8. Secondary outcomes in patients who did not enter the cohort through the vasopressor criterion
"""
import json, os, sys, time, warnings
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

warnings.filterwarnings("ignore")
W, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
SMALL = 10
rng = np.random.default_rng(2026)
cnt = lambda k: int(k) if k >= SMALL else "<10"
T0 = time.time()
say = lambda s: print(f"[{time.time() - T0:6.0f} s] {s}", flush=True)

# ---------------------------------------------------------------- data (same preparation as 02_analysis.py)
d0 = pd.read_parquet(os.path.join(W, "cohort.parquet"))
for c in d0.columns:
    if str(d0[c].dtype) in ("boolean", "bool"):
        d0[c] = d0[c].fillna(False).astype(int)
d0["female"] = d0.female.astype(int)
for c in ["low_volt", "low_volt_any", "afib", "bbb", "death30", "death_hosp", "icu48", "pressor48", "sepsis_icd", "od_pressor"]:
    d0[c] = d0[c].astype(int)
d0["fq10"], d0["age10"], d0["hr10"], d0["sbp10"], d0["qrsd10"] = d0.fqrst / 10, d0.age / 10, d0.hr / 10, d0.sbp / 10, d0.qrsd / 10
d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)

COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
COV = [c for c in COV if d[c].nunique(dropna=True) > 1]
TRIAGE = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity"]
IMP_COLS = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib", "fq10",
            "low_volt", "low_volt_any", "death30"]
R = {"n": len(d), "deaths30": int(d.death30.sum())}

# restricted cubic spline basis (Harrell), knots at the 5th, 35th, 65th and 95th percentiles of the observed angle
KN = np.percentile(d.fq10.dropna(), [5, 35, 65, 95])
R["rcs_knots_degrees"] = [round(10 * k, 1) for k in KN]


def rcs(x, k=KN):
    x = np.asarray(x, float); t = k; K = len(t); out = []
    for j in range(K - 2):
        v = (np.clip(x - t[j], 0, None) ** 3 - np.clip(x - t[K - 2], 0, None) ** 3 * (t[K - 1] - t[j]) / (t[K - 1] - t[K - 2])
             + np.clip(x - t[K - 1], 0, None) ** 3 * (t[K - 2] - t[j]) / (t[K - 1] - t[K - 2])) / (t[K - 1] - t[0]) ** 2
        out.append(v)
    return np.column_stack(out)


def add_derived(z):
    z = z.copy()
    s = rcs(z.fq10); z["fq_s1"], z["fq_s2"] = s[:, 0], s[:, 1]
    z["shock"] = ((z.od_pressor == 1) | (z.lactate_6h >= 4)).astype(int)
    z["qrs120"] = (z.qrsd10 >= 12).astype(int)
    z["age65"] = (z.age10 >= 6.5).astype(int)
    return z


def impute(x, m, seed0=0):
    out = []
    for i in range(m):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed0 + i)
        z = x.copy(); z[IMP_COLS] = imp.fit_transform(x[IMP_COLS]); out.append(add_derived(z))
    return out


def rubin(b, v):
    """Scalar Rubin pooling: returns estimate, SE, df."""
    b, v = np.asarray(b), np.asarray(v); m = len(b)
    qbar, ubar, bvar = b.mean(), v.mean(), b.var(ddof=1)
    t = ubar + (1 + 1 / m) * bvar
    df = (m - 1) * (1 + ubar / ((1 + 1 / m) * bvar)) ** 2 if bvar > 0 else 1e6
    return qbar, np.sqrt(t), df


def pool_terms(fits, term, expo=True):
    q, se, df = rubin([f.params[term] for f in fits], [f.bse[term] ** 2 for f in fits])
    tc = stats.t.ppf(.975, df); p = 2 * stats.t.sf(abs(q / se), df)
    tr = np.exp if expo else (lambda a: a)
    return {"est": round(float(tr(q)), 3), "lo": round(float(tr(q - tc * se)), 3), "hi": round(float(tr(q + tc * se)), 3), "p": float(p)}


def d1_test(fits, terms):
    """Multivariate Wald test pooled over imputations (D1; Li, Raghunathan and Rubin 1991)."""
    m, k = len(fits), len(terms)
    Q = np.array([f.params[terms].values for f in fits]); U = [f.cov_params().loc[terms, terms].values for f in fits]
    qbar, ubar = Q.mean(0), np.mean(U, 0); B = np.cov(Q.T, ddof=1).reshape(k, k)
    r = (1 + 1 / m) * np.trace(B @ np.linalg.inv(ubar)) / k
    D = float(qbar @ np.linalg.inv(ubar) @ qbar) / (k * (1 + r))
    v = k * (m - 1)
    w = 4 + (v - 4) * (1 + (1 - 2 / v) / r) ** 2 if v > 4 else v * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2
    return {"F": round(D, 3), "df1": k, "df2": round(w, 1), "p": float(stats.f.sf(D, k, w))}


say(f"cohort: {len(d)} patients; imputing 20 data sets")
dd = add_derived(d)
imps = impute(d, 20)
f_ = lambda expo, cov: f"death30 ~ {expo} + " + " + ".join(cov)

# ---------------------------------------------------------------- 1. interaction tests
say("1. interaction tests")
SUBS = [("afib", "Atrial fibrillation or flutter vs other rhythms"), ("qrs120", "QRS >= 120 vs < 120 ms"), ("age65", "Age >= 65 vs < 65 years"),
        ("shock", "Shock vs no shock"), ("female", "Women vs men")]
rows = []
for expo, elab in [("low_volt", "Low QRS voltage, limb leads"), ("fq10", "Angle per 10°")]:
    for mod, mlab in SUBS:
        cov = [c for c in COV if c != mod and not (mod == "qrs120" and c == "qrsd10")]
        form = f"death30 ~ {expo} * {mod} + " + " + ".join(cov)
        cc = dd.dropna(subset=COV + [expo, "death30"])
        try:
            fc = smf.logit(form, cc).fit(disp=0); p_cc = float(fc.pvalues[f"{expo}:{mod}"])
            ratio_cc = round(float(np.exp(fc.params[f"{expo}:{mod}"])), 2)
        except Exception:
            p_cc, ratio_cc = None, None
        fits = [smf.logit(form, z).fit(disp=0) for z in imps]
        pm = pool_terms(fits, f"{expo}:{mod}")
        rows.append({"exposure": elab, "modifier": mlab, "ratio_of_OR_complete_case": ratio_cc, "p_interaction_complete_case": p_cc,
                     "ratio_of_OR_MI": pm["est"], "lo_MI": pm["lo"], "hi_MI": pm["hi"], "p_interaction_MI": pm["p"]})
pd.DataFrame(rows).to_csv(os.path.join(O, "rev_interactions.csv"), index=False)

# ---------------------------------------------------------------- 2. restricted cubic spline, pooled
say("2. restricted cubic spline")
sp_form = f_("fq10 + fq_s1 + fq_s2", COV)
sp_fits = [smf.logit(sp_form, z).fit(disp=0) for z in imps]
R["rcs_p_overall"] = d1_test(sp_fits, ["fq10", "fq_s1", "fq_s2"])
R["rcs_p_nonlinear"] = d1_test(sp_fits, ["fq_s1", "fq_s2"])
lin_fits = [smf.logit(f_("fq10", COV), z).fit(disp=0) for z in imps]
R["linear_per10"] = pool_terms(lin_fits, "fq10")
terms = ["fq10", "fq_s1", "fq_s2"]
Q = np.array([f.params[terms].values for f in sp_fits]); U = np.mean([f.cov_params().loc[terms, terms].values for f in sp_fits], 0)
B = np.cov(Q.T, ddof=1); V = U + (1 + 1 / len(sp_fits)) * B; qb = Q.mean(0)
grid = np.arange(0, 18.01, 0.5); ref = 2.0
G = np.column_stack([grid, rcs(grid)]) - np.r_[ref, rcs([ref])[0]]
lp = G @ qb; se = np.sqrt(np.einsum("ij,jk,ik->i", G, V, G))
pd.DataFrame({"angle": grid * 10, "OR_vs_20": np.exp(lp), "lo": np.exp(lp - 1.96 * se), "hi": np.exp(lp + 1.96 * se)}).round(3).to_csv(
    os.path.join(O, "rev_spline_rcs.csv"), index=False)
n_gt150 = int((d.fqrst > 150).sum()); R["angle_gt150"] = {"n": cnt(n_gt150), "pct": round(100 * n_gt150 / len(d), 1)}


# ---------------------------------------------------------------- 3 and 4. discrimination
def delong(y, s1, s2):
    y = np.asarray(y, bool); pos, neg = np.where(y)[0], np.where(~y)[0]

    def comps(s):
        X, Y = s[pos], s[neg]; m_, n_ = len(X), len(Y)
        r = stats.rankdata(np.r_[X, Y]); auc = (r[:m_].sum() - m_ * (m_ + 1) / 2) / (m_ * n_)
        return auc, (r[:m_] - stats.rankdata(X)) / n_, 1 - (r[m_:] - stats.rankdata(Y)) / m_
    a1, x1, y1 = comps(np.asarray(s1)); a2, x2, y2 = comps(np.asarray(s2))
    S10, S01 = np.cov(np.vstack([x1, x2])), np.cov(np.vstack([y1, y2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / len(pos) + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / len(neg)
    return a1, a2, float(2 * stats.norm.sf(abs(a2 - a1) / np.sqrt(var)))


def calib(y, p):
    p = np.asarray(p, float); lp = np.log(p / (1 - p)); y = np.asarray(y)
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return float(citl), float(slope)


def validate(form, data, B=200):
    """Apparent AUC plus bootstrap optimism-corrected AUC, calibration intercept and slope (Harrell)."""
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
    return {"auc_apparent": round(app, 4), "auc_corrected": round(app - float(np.mean(opt)), 4),
            "calibration_intercept": round(float(np.mean(ints)), 3), "calibration_slope": round(float(np.mean(slopes)), 3), "B_ok": len(opt)}


def compare(f0, f1, data, label, B=1000):
    m0 = smf.logit(f0, data).fit(disp=0); m1 = smf.logit(f1, data).fit(disp=0)
    a0, a1, p = delong(data.death30, m0.predict(data), m1.predict(data)); diffs = []
    for _ in range(B):
        b = data.iloc[rng.integers(0, len(data), len(data))]
        try:
            diffs.append(roc_auc_score(b.death30, smf.logit(f1, b).fit(disp=0).predict(b)) - roc_auc_score(b.death30, smf.logit(f0, b).fit(disp=0).predict(b)))
        except Exception:
            pass
    v0, v1 = validate(f0, data), validate(f1, data)
    return {"comparison": label, "n": cnt(len(data)), "events": cnt(int(data.death30.sum())), "auc_0": round(a0, 4), "auc_1": round(a1, 4),
            "delta_auc": round(a1 - a0, 4), "delta_lo": round(float(np.percentile(diffs, 2.5)), 4), "delta_hi": round(float(np.percentile(diffs, 97.5)), 4),
            "p_delong": p, "auc_0_corrected": v0["auc_corrected"], "auc_1_corrected": v1["auc_corrected"],
            "cal_intercept_0": v0["calibration_intercept"], "cal_slope_0": v0["calibration_slope"],
            "cal_intercept_1": v1["calibration_intercept"], "cal_slope_1": v1["calibration_slope"]}


say("3. discrimination, full clinical model (complete cases)")
ECG2 = ["fq10", "low_volt"]; ECG4 = ["fq10", "low_volt", "afib", "qrsd10"]
cc_full = dd.dropna(subset=COV + ["fq10"])
disc = [compare(f_("1", COV).replace("1 + ", ""), f_(" + ".join(ECG2), COV), cc_full, "Full clinical model vs + angle and low voltage"),
        compare(f_("1", COV).replace("1 + ", ""), f_("low_volt", COV), cc_full, "Full clinical model vs + low voltage")]
say("4. discrimination, triage-only model (complete cases)")
cc_tri = dd.dropna(subset=TRIAGE + ECG4)
disc += [compare(f_("1", TRIAGE).replace("1 + ", ""), f_(" + ".join(ECG2), TRIAGE), cc_tri, "Triage model vs + angle and low voltage"),
         compare(f_("1", TRIAGE).replace("1 + ", ""), f_(" + ".join(ECG4), TRIAGE), cc_tri, "Triage model vs + angle, low voltage, AF and QRS duration")]
pd.DataFrame(disc).to_csv(os.path.join(O, "rev_discrimination.csv"), index=False)

say("3-4. AUC in each imputed data set (all patients)")
mi_rows = []
for i, z in enumerate(imps):
    for lab, c0, c1 in [("full", COV, COV + ECG2), ("triage", TRIAGE, TRIAGE + ECG2), ("triage_ecg4", TRIAGE, TRIAGE + ECG4)]:
        p0 = smf.logit("death30 ~ " + " + ".join(c0), z).fit(disp=0).predict(z)
        p1 = smf.logit("death30 ~ " + " + ".join([c for c in c1 if c not in c0] + c0), z).fit(disp=0).predict(z)
        mi_rows.append({"imputation": i + 1, "model": lab, "auc_0": roc_auc_score(z.death30, p0), "auc_1": roc_auc_score(z.death30, p1)})
mi = pd.DataFrame(mi_rows); mi["delta"] = mi.auc_1 - mi.auc_0
mi.groupby("model")[["auc_0", "auc_1", "delta"]].agg(["mean", "min", "max"]).round(4).to_csv(os.path.join(O, "rev_discrimination_MI.csv"))

nb = []
for thr in np.arange(0.05, 0.51, 0.05):
    y = cc_tri.death30
    for name, form in [("triage", f_("1", TRIAGE).replace("1 + ", "")), ("triage+ECG", f_(" + ".join(ECG2), TRIAGE))]:
        pr = smf.logit(form, cc_tri).fit(disp=0).predict(cc_tri)
        tp, fp = ((pr >= thr) & (y == 1)).sum(), ((pr >= thr) & (y == 0)).sum()
        nb.append({"threshold": round(thr, 2), "model": name, "net_benefit": (tp - fp * thr / (1 - thr)) / len(cc_tri)})
    nb.append({"threshold": round(thr, 2), "model": "treat all", "net_benefit": y.mean() - (1 - y.mean()) * thr / (1 - thr)})
pd.DataFrame(nb).round(4).to_csv(os.path.join(O, "rev_decision_curve_triage.csv"), index=False)

# associations adjusted for triage variables only (MI): what the ECG adds at the bedside
tri_rows = []
for expo, lab in [("low_volt", "Low QRS voltage, limb leads"), ("fq10", "Angle per 10°")]:
    r_ = pool_terms([smf.logit(f_(expo, TRIAGE), z).fit(disp=0) for z in imps], expo)
    tri_rows.append({"exposure": lab, "adjustment": "triage variables only", "OR": r_["est"], "lo": r_["lo"], "hi": r_["hi"], "p": r_["p"]})

# ---------------------------------------------------------------- 5. Cox model
say("5. Cox model")
cox_rows = []
for expo, lab in [("low_volt", "Low QRS voltage, limb leads"), ("fq10", "Angle per 10°")]:
    fits = []
    for z in imps:
        t = z.days_to_death.where(z.death30 == 1, 30).clip(0.01, 30).values
        X = z[[expo] + COV]
        fits.append(PHReg(t, X, status=z.death30.values, ties="efron").fit())
    b = [f.params[0] for f in fits]; v = [f.bse[0] ** 2 for f in fits]
    q, se, df = rubin(b, v); tc = stats.t.ppf(.975, df)
    cox_rows.append({"exposure": lab, "model": "Cox, adjusted (MI)", "HR": round(float(np.exp(q)), 2), "lo": round(float(np.exp(q - tc * se)), 2),
                     "hi": round(float(np.exp(q + tc * se)), 2), "p": float(2 * stats.t.sf(abs(q / se), df))})

# ---------------------------------------------------------------- 6. 50 imputations
say("6. 50 imputations")
imps50 = impute(d, 50, seed0=1000)
for expo, lab in [("low_volt", "Low QRS voltage, limb leads"), ("fq10", "Angle per 10°")]:
    r_ = pool_terms([smf.logit(f_(expo, COV), z).fit(disp=0) for z in imps50], expo)
    tri_rows.append({"exposure": lab, "adjustment": "full covariates, 50 imputations", "OR": r_["est"], "lo": r_["lo"], "hi": r_["hi"], "p": r_["p"]})
pd.DataFrame(tri_rows + [dict(exposure=r["exposure"], adjustment=r["model"], OR=r["HR"], lo=r["lo"], hi=r["hi"], p=r["p"]) for r in cox_rows]).to_csv(
    os.path.join(O, "rev_additional_estimates.csv"), index=False)

# ---------------------------------------------------------------- 7. imputation diagnostics
say("7. imputation diagnostics")
diag = []
for c in IMP_COLS:
    miss = d[c].isna()
    if miss.sum() == 0:
        continue
    obs = d.loc[~miss, c]; impv = np.concatenate([z.loc[miss, c].values for z in imps])
    diag.append({"variable": c, "missing_n": cnt(int(miss.sum())), "missing_pct": round(100 * miss.mean(), 1),
                 "missing_pct_died": round(100 * d.loc[d.death30 == 1, c].isna().mean(), 1), "missing_pct_survived": round(100 * d.loc[d.death30 == 0, c].isna().mean(), 1),
                 "observed_mean": round(obs.mean(), 3), "observed_sd": round(obs.std(), 3),
                 "imputed_mean": round(float(impv.mean()), 3) if miss.sum() >= SMALL else "<10", "imputed_sd": round(float(impv.std()), 3) if miss.sum() >= SMALL else "<10",
                 "imputed_p01": round(float(np.percentile(impv, 1)), 3) if miss.sum() >= SMALL else "<10",
                 "imputed_p99": round(float(np.percentile(impv, 99)), 3) if miss.sum() >= SMALL else "<10"})
pd.DataFrame(diag).to_csv(os.path.join(O, "rev_imputation_diagnostics.csv"), index=False)
R["complete_case_full_model"] = {"n": cnt(len(cc_full)), "events": cnt(int(cc_full.death30.sum()))}
R["complete_case_triage_model"] = {"n": cnt(len(cc_tri)), "events": cnt(int(cc_tri.death30.sum()))}

# ---------------------------------------------------------------- 8. secondary outcomes without the vasopressor entry criterion
say("8. secondary outcomes, no vasopressor in the sepsis window")
sub = dd[dd.od_pressor == 0]; sec = []
for o in ["icu48", "pressor48", "death_hosp", "death30"]:
    x = sub.dropna(subset=COV + ["low_volt", o]); ev, ex = int(x[o].sum()), int(x.low_volt.sum())
    if min(ev, ex, len(x) - ev) < SMALL:
        sec.append({"outcome": o, "n": cnt(len(x)), "events": cnt(ev), "exposed": cnt(ex), "OR": None}); continue
    ft = smf.logit(f_("low_volt", COV).replace("death30 ~", f"{o} ~"), x).fit(disp=0); ci = ft.conf_int().loc["low_volt"]
    sec.append({"outcome": o, "n": cnt(len(x)), "events": cnt(ev), "exposed": cnt(ex), "OR": round(float(np.exp(ft.params["low_volt"])), 2),
                "lo": round(float(np.exp(ci[0])), 2), "hi": round(float(np.exp(ci[1])), 2)})
pd.DataFrame(sec).to_csv(os.path.join(O, "rev_secondary_no_pressor_entry.csv"), index=False)

json.dump(R, open(os.path.join(O, "rev_key_results.json"), "w"), indent=1, default=float)
say("done. New files in the results folder start with rev_")
