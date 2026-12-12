#!/usr/bin/env python3
"""
Scenario A, full cohort: waveform-measured low QRS voltage, spatial QRS-T angle and the ECG selection table.

Run locally on the investigator's computer ONLY (PhysioNet DUA). Satır düzeyinde veri work/ içinde kalır;
results klasörüne yalnızca özet tablolar yazılır, 10'dan küçük hücreler "<10" olarak gizlenir.

Önce tüm ilk acil EKG'lerini indirin (yaklaşık 1,3 GB; daha önce inenler atlanır):
    python scripts/waveform/01_download_wfdb_waveforms.py D:/mimic work --mode full
Sonra:
    python scripts/waveform/08_full_cohort_analysis.py D:/mimic work results/waveform_full

Outputs (results_full/):
  A1_full_agreement.csv        device statement vs waveform-measured limb-lead low voltage, whole cohort, Wilson CIs
  A2_full_mortality_models.csv statement, measured low voltage (alone and mutually adjusted), mean limb amplitude
  A3_full_angle_models.csv     frontal (machine) and Kors spatial QRS-T angle in the SAME patients, per 10° and per SD
  A4_coverage.csv              how many first-visit ECGs were found, read and measured
  B1_full_selection.csv        sepsis admissions: included vs ECG excluded (paced / invalid axes) vs no ED ECG
"""

import argparse
import importlib.util
import os
import sys
import warnings

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
SMALL = 10
N_IMP = 20

# reuse the measurement and pooling code of script 02 unchanged
_spec = importlib.util.spec_from_file_location("wf02", os.path.join(HERE, "02_wfdb_low_voltage_and_spatial.py"))
wf02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wf02)
measure_wfdb, rubin_or = wf02.measure_wfdb, wf02.rubin_or


def cnt(k):
    return int(k) if k >= SMALL else "<10"


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return round(100 * k / n, 1), round(100 * lo, 1), round(100 * hi, 1)


def smd_bin(a, b):
    p1, p2 = a.mean(), b.mean()
    den = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2.0)
    return round(float((p1 - p2) / den), 3) if den > 0 else 0.0


def smd_cont(a, b):
    a, b = a.dropna(), b.dropna()
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
    return round(float((a.mean() - b.mean()) / sd), 3) if sd > 0 else 0.0


# covariates and physiological bounds, as in 06_revision2_analyses.py (temperature in °F as recorded in MIMIC-IV-ED)
COV = ["age10", "female", "hr10", "rr_tri", "sbp10", "temp", "spo2", "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
RANGE = {"hr10": (2.0, 25.0), "rr_tri": (4, 60), "sbp10": (4.0, 26.0), "temp": (86.0, 109.4), "spo2": (50, 100),
         "acuity": (1, 5), "lactate_6h": (0.3, 30.0), "creat_6h": (0.1, 20.0), "qrsd10": (4.0, 25.0)}


def impute(df, cols, seed0):
    """Bounded chained-equation imputation. Only the covariates have missing values; the exposures and the
    outcome are complete, enter the imputation model as predictors and come back unchanged."""
    allc = list(df.columns)
    miss = [c for c in allc if df[c].isna().any() and c not in cols]
    if miss:
        raise SystemExit(f"[HATA] Beklenmeyen eksik değer: {miss}")
    lo = [RANGE.get(c, (-np.inf, np.inf))[0] for c in allc]
    hi = [RANGE.get(c, (-np.inf, np.inf))[1] for c in allc]
    out = []
    for i in range(N_IMP):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=seed0 + i, min_value=lo, max_value=hi)
        z = pd.DataFrame(imp.fit_transform(df[allc].astype(float)), columns=allc, index=df.index)
        for c in allc:
            if c not in cols:
                z[c] = df[c]
        out.append(z)
    return out


def pooled(imps, terms, covs, label_map, n, deaths):
    form = "death30 ~ " + " + ".join(terms + covs)
    fits = [smf.logit(form, z).fit(disp=0) for z in imps]
    rows = []
    for t in terms:
        o, l_, h_, p_ = rubin_or(fits, t)
        rows.append({"model": " + ".join(label_map[x] for x in terms), "exposure": label_map[t], "n": cnt(n),
                     "deaths30": cnt(deaths), "OR": o, "CI_lo": l_, "CI_hi": h_, "p": p_})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mimic_dir")
    ap.add_argument("work_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--remeasure", action="store_true", help="discard the cached measurements in work/ and measure everything again")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---------------------------------------------------------------- cohort (first visit per patient)
    d0 = pd.read_parquet(os.path.join(a.work_dir, "cohort.parquet"))
    d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)
    con = duckdb.connect(os.path.join(a.work_dir, "mimic.duckdb"), read_only=True)
    ecg_map = con.execute("SELECT stay_id::BIGINT AS stay_id, study_id::BIGINT AS study_id FROM ecg1").df()
    d = d.drop(columns=[c for c in ["study_id"] if c in d.columns]).merge(ecg_map, on="stay_id", how="inner")
    recs = pd.read_csv(os.path.join(a.mimic_dir, "ecg", "record_list.csv"), usecols=["study_id", "path"])
    recs["study_id"] = recs.study_id.astype("int64")
    d = d.merge(recs, on="study_id", how="left")
    n_cohort = len(d)

    # ---------------------------------------------------------------- waveform measurement (cached in work/, never exported)
    cache = os.path.join(a.work_dir, "wfdb_measures_full.parquet")
    w = pd.read_parquet(cache) if (os.path.exists(cache) and not a.remeasure) else pd.DataFrame(columns=["study_id"])
    done = set(w.study_id.astype("int64")) if len(w) else set()
    ecg_root = os.path.join(a.mimic_dir, "ecg")
    todo = [r for r in d.itertuples(index=False) if pd.notna(r.path) and int(r.study_id) not in done]
    print(f"[INFO] Önbellekte {len(done)} ölçüm var; ölçülecek yeni kayıt adayı: {len(todo)}")
    rows, n_files = [], 0
    for i, r in enumerate(todo, start=1):
        base = os.path.join(ecg_root, str(r.path).replace("/", os.sep))
        if os.path.exists(base + ".hea") and os.path.exists(base + ".dat"):
            n_files += 1
            res = measure_wfdb(base, compute_spatial=True)
            res["study_id"] = r.study_id
            rows.append(res)
        if i % 500 == 0 or i == len(todo):
            print(f"\r[{i}/{len(todo)}] yeni ölçülen dosya={n_files}", end="", flush=True)
    if todo:
        print()
    if rows:
        w = pd.concat([w, pd.DataFrame(rows)], ignore_index=True) if len(w) else pd.DataFrame(rows)
        w.to_parquet(cache, index=False)
    missing = len(todo) - n_files
    if missing:
        print(f"[UYARI] {missing} EKG'nin dosyası diskte yok (indirme hatası). 01b_download_wfdb_retry.py ile tamamlayıp bu betiği yeniden çalıştırın; ölçülenler tekrar ölçülmez.")
    m = d.merge(w, on="study_id", how="left")
    m["wfdb_ok"] = m["wfdb_ok"].fillna(False).astype(bool)
    ok = m[m.wfdb_ok].copy()

    cov_rows = [
        {"step": "First-visit cohort with an ED ECG", "n": cnt(n_cohort)},
        {"step": "Waveform file found in MIMIC-IV-ECG record list", "n": cnt(int(d.path.notna().sum()))},
        {"step": "Waveform read and QRS measured", "n": cnt(len(ok))},
        {"step": "Spatial QRS-T angle measured", "n": cnt(int(ok.spatial_qrst.notna().sum()) if "spatial_qrst" in ok else 0)},
        {"step": "Measured share of cohort, %", "n": round(100 * len(ok) / n_cohort, 1)},
    ]
    pd.DataFrame(cov_rows, dtype=object).to_csv(os.path.join(a.out_dir, "A4_coverage.csv"), index=False)
    if len(ok) < 0.9 * n_cohort:
        print(f"[UYARI] Kohortun yalnızca %{100 * len(ok) / n_cohort:.1f}'i ölçüldü. Önce --mode full ile tüm EKG'leri indirin; "
              "aksi halde sonuçlar tam kohortu temsil etmez.")

    # ---------------------------------------------------------------- A1 agreement in the whole cohort
    y = ok.lv_measured_limb.astype(int).values
    s = ok.low_volt.astype(int).values
    tp, fp = int(((s == 1) & (y == 1)).sum()), int(((s == 1) & (y == 0)).sum())
    fn, tn = int(((s == 0) & (y == 1)).sum()), int(((s == 0) & (y == 0)).sum())
    rows = [{"measure": "n measured", "value": cnt(len(ok))},
            {"measure": "Device statement positive, n", "value": cnt(int(s.sum()))},
            {"measure": "Measured limb-lead low voltage (all limb leads < 0.5 mV), n", "value": cnt(int(y.sum()))},
            {"measure": "TP / FP / FN / TN", "value": f"{cnt(tp)} / {cnt(fp)} / {cnt(fn)} / {cnt(tn)}"},
            {"measure": "Cohen kappa", "value": round(float(cohen_kappa_score(y, s)), 3)}]
    for lab, k, n in [("Prevalence, statement, %", int(s.sum()), len(ok)), ("Prevalence, measured, %", int(y.sum()), len(ok)),
                      ("Sensitivity of statement, %", tp, tp + fn), ("Specificity of statement, %", tn, tn + fp),
                      ("PPV of statement, %", tp, tp + fp), ("NPV of statement, %", tn, tn + fn)]:
        if n:
            p, lo, hi = wilson(k, n)
            rows.append({"measure": lab, "value": f"{p} ({lo}-{hi})"})
    if "lv_measured_prec" in ok:
        pr = ok.lv_measured_prec.dropna().astype(int)
        p, lo, hi = wilson(int(pr.sum()), len(pr))
        rows.append({"measure": "Prevalence, measured precordial low voltage (all < 1.0 mV), %", "value": f"{p} ({lo}-{hi})"})
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "A1_full_agreement.csv"), index=False)
    print("[OK] A1_full_agreement.csv")

    # ---------------------------------------------------------------- model frame
    ok["age10"], ok["hr10"], ok["sbp10"], ok["qrsd10"] = ok.age / 10, ok.hr / 10, ok.sbp / 10, ok.qrsd / 10
    for c in ["female", "afib", "low_volt", "lv_measured_limb", "death30"]:
        ok[c] = ok[c].astype(float).fillna(0).astype(int)
    ok["amp_dec02"] = -ok.mean_limb_mv / 0.2          # OR per 0.2 mV lower mean limb-lead QRS amplitude
    ok["fq10"] = ok.fqrst / 10
    ok["sp10"] = ok.spatial_qrst / 10 if "spatial_qrst" in ok else np.nan
    covs = [c for c in COV if c in ok.columns and ok[c].nunique(dropna=True) > 1]
    nd = int(ok.death30.sum())
    lab = {"low_volt": "Device limb-lead low-voltage statement", "lv_measured_limb": "Measured limb-lead low voltage (< 0.5 mV)",
           "amp_dec02": "Mean limb-lead QRS amplitude, per 0.2 mV lower", "fq10": "Frontal QRS-T angle (machine), per 10°",
           "sp10": "Spatial QRS-T angle (Kors), per 10°", "fq_sd": "Frontal QRS-T angle, per SD", "sp_sd": "Spatial QRS-T angle, per SD"}

    # ---------------------------------------------------------------- A2 voltage models (all measured patients)
    base_cols = covs + ["death30", "low_volt", "lv_measured_limb", "amp_dec02"]
    imps = impute(ok[base_cols], covs, 200)
    rows = []
    for terms in (["low_volt"], ["lv_measured_limb"], ["low_volt", "lv_measured_limb"], ["amp_dec02"]):
        rows += pooled(imps, terms, covs, lab, len(ok), nd)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "A2_full_mortality_models.csv"), index=False)
    print("[OK] A2_full_mortality_models.csv")

    # ---------------------------------------------------------------- A3 frontal vs spatial angle in the SAME patients
    sp = ok.dropna(subset=["fqrst", "spatial_qrst"]).copy()
    if len(sp) >= 100:
        sp["fq_sd"] = (sp.fqrst - sp.fqrst.mean()) / sp.fqrst.std()
        sp["sp_sd"] = (sp.spatial_qrst - sp.spatial_qrst.mean()) / sp.spatial_qrst.std()
        imps_s = impute(sp[covs + ["death30", "fq10", "sp10", "fq_sd", "sp_sd"]], covs, 300)
        nds = int(sp.death30.sum())
        rows = []
        for terms in (["fq10"], ["sp10"], ["fq_sd"], ["sp_sd"], ["fq_sd", "sp_sd"]):
            rows += pooled(imps_s, terms, covs, lab, len(sp), nds)
        desc = pd.DataFrame([{"model": "description", "exposure": "Frontal angle, median (IQR)", "n": cnt(len(sp)), "deaths30": cnt(nds),
                              "OR": f"{sp.fqrst.median():.1f} ({sp.fqrst.quantile(.25):.1f}-{sp.fqrst.quantile(.75):.1f})"},
                             {"model": "description", "exposure": "Spatial angle, median (IQR)", "n": cnt(len(sp)), "deaths30": cnt(nds),
                              "OR": f"{sp.spatial_qrst.median():.1f} ({sp.spatial_qrst.quantile(.25):.1f}-{sp.spatial_qrst.quantile(.75):.1f})"},
                             {"model": "description", "exposure": "Spearman rho, frontal vs spatial", "n": cnt(len(sp)), "deaths30": cnt(nds),
                              "OR": round(float(sp[["fqrst", "spatial_qrst"]].corr(method="spearman").iloc[0, 1]), 3)}])
        pd.concat([desc, pd.DataFrame(rows)], ignore_index=True).to_csv(os.path.join(a.out_dir, "A3_full_angle_models.csv"), index=False)
        print("[OK] A3_full_angle_models.csv")

    # ---------------------------------------------------------------- B1 selection table with three groups
    sel = con.execute("""
        WITH anyecg AS (
          SELECT DISTINCT e.stay_id FROM ed e JOIN ecg g ON g.subject_id = e.subject_id
           AND g.ecg_time BETWEEN e.intime - INTERVAL 1 HOUR AND e.outtime
          WHERE e.stay_id IN (SELECT stay_id FROM sepsis))
        SELECT e.stay_id, e.age, (e.gender = 'F') AS female,
               s.od_lactate, s.od_creat, s.od_bili, s.od_plt, s.od_sbp, s.od_pressor, s.od_vent,
               (g.stay_id IS NOT NULL) AS included, (x.stay_id IS NOT NULL) AS any_ecg,
               (a.hospital_expire_flag = 1) AS death_hosp,
               (date_diff('day', e.intime, COALESCE(a.deathtime, CAST(e.dod AS TIMESTAMP))) <= 30) AS death30
        FROM ed e JOIN sepsis s USING (stay_id)
        LEFT JOIN ecg1 g USING (stay_id) LEFT JOIN anyecg x USING (stay_id) LEFT JOIN adm a USING (hadm_id)""").df()
    con.close()
    for c in ["female", "od_lactate", "od_creat", "od_bili", "od_plt", "od_sbp", "od_pressor", "od_vent", "included", "any_ecg", "death_hosp", "death30"]:
        sel[c] = sel[c].fillna(False).astype(int)
    g_inc = sel[sel.included == 1]
    g_exc = sel[(sel.included == 0) & (sel.any_ecg == 1)]
    g_no = sel[sel.any_ecg == 0]
    rows = [{"variable": "Sepsis admissions, n", "included": cnt(len(g_inc)), "ecg_excluded": cnt(len(g_exc)), "no_ed_ecg": cnt(len(g_no)), "smd_included_vs_no_ecg": ""}]
    items = [("age", "Age, years (mean)", False), ("female", "Female (%)", True), ("death30", "30-day mortality (%)", True),
             ("death_hosp", "In-hospital mortality (%)", True), ("od_lactate", "Lactate >= 2 mmol/L (%)", True),
             ("od_sbp", "Systolic BP < 90 mmHg (%)", True), ("od_pressor", "Vasopressor criterion (%)", True),
             ("od_vent", "Invasive ventilation (%)", True), ("od_creat", "Creatinine >= 2 mg/dL (%)", True),
             ("od_bili", "Bilirubin >= 2 mg/dL (%)", True), ("od_plt", "Platelets < 100 (%)", True)]
    for col, label, is_bin in items:
        if is_bin:
            v = [round(100 * g[col].mean(), 1) if len(g) >= SMALL else "<10" for g in (g_inc, g_exc, g_no)]
            smd = smd_bin(g_inc[col], g_no[col])
        else:
            v = [round(g[col].mean(), 1) if len(g) >= SMALL else "<10" for g in (g_inc, g_exc, g_no)]
            smd = smd_cont(g_inc[col], g_no[col])
        rows.append({"variable": label, "included": v[0], "ecg_excluded": v[1], "no_ed_ecg": v[2], "smd_included_vs_no_ecg": smd})
    pd.DataFrame(rows, dtype=object).to_csv(os.path.join(a.out_dir, "B1_full_selection.csv"), index=False)
    print("[OK] B1_full_selection.csv")
    print(f"[BİTTİ] Özet tablolar: {a.out_dir}  (work/ içindeki ölçüm önbelleği bilgisayarda kalır)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
