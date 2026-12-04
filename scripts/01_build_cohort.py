"""Build the Paper 3 cohort from the raw MIMIC files with DuckDB.

Run on your own computer:  python 01_build_cohort.py D:/mimic work results
  D:/mimic  folder made by 00_download.py (subfolders ecg, ed, hosp, icu)
  work      row-level output (cohort.parquet). It stays on your computer: never upload or share it.
  results   aggregate output only (flow chart, phrase counts); safe to share, cells < 10 suppressed.
"""
import json, os, re, sys, duckdb, pandas as pd

M, W, O = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(W, exist_ok=True); os.makedirs(O, exist_ok=True)
con = duckdb.connect(os.path.join(W, "mimic.duckdb"))
con.execute("PRAGMA threads=4; SET preserve_insertion_order=false")
f = lambda sub, name: os.path.join(M, sub, name).replace("\\", "/")
flow = {}
SMALL = 10


def q(sql):
    return con.execute(sql).df()


def n(table):
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


ABX = ("amikacin|amoxicillin|ampicillin|augmentin|azithromycin|aztreonam|bactrim|cefazolin|cefepime|cefotaxime|cefotetan|cefoxitin|"
       "cefpodoxime|ceftaroline|ceftazidime|ceftriaxone|cefuroxime|cephalexin|cipro|clarithromycin|clindamycin|daptomycin|doxycycline|"
       "ertapenem|erythromycin|gentamicin|imipenem|levofloxacin|linezolid|meropenem|metronidazole|minocycline|moxifloxacin|nafcillin|"
       "nitrofurantoin|oxacillin|penicillin|piperacillin|rifampin|sulfamethoxazole|tazobactam|tigecycline|tobramycin|trimethoprim|"
       "unasyn|vancomycin|zosyn|cefdinir|cefadroxil|dicloxacillin|levaquin|flagyl|rocephin|zithromax")
NOT_SYSTEMIC = "ophth|ointment|cream|topical|lotion|drop|gel|otic|eye|ear |inhal|neb|lock|irrig|bladder"
PRESSORS = "norepinephrine|levophed|epinephrine|vasopressin|phenylephrine|dopamine"

# ---------------------------------------------------------------- 1. ED stays of admitted adults
con.execute(f"""
CREATE OR REPLACE TABLE ed AS
SELECT e.subject_id, e.hadm_id, e.stay_id, CAST(e.intime AS TIMESTAMP) intime, CAST(e.outtime AS TIMESTAMP) outtime,
       e.arrival_transport, e.disposition, p.gender, p.anchor_age + (year(CAST(e.intime AS TIMESTAMP)) - p.anchor_year) AS age,
       CAST(p.dod AS DATE) dod
FROM read_csv_auto('{f("ed", "edstays.csv.gz")}') e
JOIN read_csv_auto('{f("hosp", "patients.csv.gz")}') p USING (subject_id)""")
flow["ed_stays"] = n("ed")
con.execute("DELETE FROM ed WHERE age < 18"); flow["adult"] = n("ed")
con.execute("DELETE FROM ed WHERE hadm_id IS NULL"); flow["admitted"] = n("ed")
con.execute(f"""
CREATE OR REPLACE TABLE adm AS SELECT hadm_id, CAST(admittime AS TIMESTAMP) admittime, CAST(dischtime AS TIMESTAMP) dischtime,
       CAST(deathtime AS TIMESTAMP) deathtime, admission_location, hospital_expire_flag
FROM read_csv_auto('{f("hosp", "admissions.csv.gz")}') WHERE hadm_id IN (SELECT hadm_id FROM ed)""")
con.execute("DELETE FROM ed WHERE hadm_id IN (SELECT hadm_id FROM adm WHERE admission_location ILIKE '%TRANSFER FROM%HOSP%')")
flow["not_transfer_in"] = n("ed")

# ---------------------------------------------------------------- 2. suspected infection (culture + antibiotic)
con.execute(f"""
CREATE OR REPLACE TABLE cult AS
SELECT DISTINCT m.subject_id, COALESCE(CAST(m.charttime AS TIMESTAMP), CAST(m.chartdate AS TIMESTAMP)) t
FROM read_csv_auto('{f("hosp", "microbiologyevents.csv.gz")}', all_varchar=true) m
WHERE upper(m.spec_type_desc) LIKE '%BLOOD CULTURE%' AND m.subject_id::BIGINT IN (SELECT subject_id FROM ed)""")
con.execute(f"""
CREATE OR REPLACE TABLE abx AS
SELECT subject_id, CAST(charttime AS TIMESTAMP) t FROM read_csv_auto('{f("ed", "pyxis.csv.gz")}')
 WHERE regexp_matches(lower(name), '{ABX}') AND NOT regexp_matches(lower(name), '{NOT_SYSTEMIC}')
UNION ALL
SELECT subject_id::BIGINT, CAST(charttime AS TIMESTAMP) FROM read_csv_auto('{f("hosp", "emar.csv.gz")}', all_varchar=true)
 WHERE regexp_matches(lower(medication), '{ABX}') AND NOT regexp_matches(lower(medication), '{NOT_SYSTEMIC}')
   AND (lower(event_txt) LIKE '%administ%' OR event_txt IN ('Started', 'Restarted', 'Confirmed'))
UNION ALL
SELECT subject_id::BIGINT, CAST(starttime AS TIMESTAMP) FROM read_csv_auto('{f("hosp", "prescriptions.csv.gz")}', all_varchar=true)
 WHERE regexp_matches(lower(drug), '{ABX}') AND NOT regexp_matches(lower(drug), '{NOT_SYSTEMIC}')
   AND upper(COALESCE(route, '')) IN ('IV', 'IV DRIP', 'IV BOLUS', 'PO', 'PO/NG', 'NG', 'IM', 'PB', 'IVPCA', 'ORAL', 'G TUBE', 'J TUBE', 'NU')""")
con.execute("DELETE FROM abx WHERE subject_id NOT IN (SELECT subject_id FROM ed) OR t IS NULL")
con.execute("""
CREATE OR REPLACE TABLE susp AS
SELECT e.stay_id, min(least(c.t, a.t)) t0
FROM ed e JOIN cult c ON c.subject_id = e.subject_id AND c.t BETWEEN e.intime - INTERVAL 24 HOUR AND e.intime + INTERVAL 96 HOUR
          JOIN abx a  ON a.subject_id = e.subject_id AND a.t BETWEEN e.intime - INTERVAL 24 HOUR AND e.intime + INTERVAL 96 HOUR
WHERE (a.t BETWEEN c.t AND c.t + INTERVAL 72 HOUR) OR (c.t BETWEEN a.t AND a.t + INTERVAL 24 HOUR)
GROUP BY e.stay_id""")
con.execute("""CREATE OR REPLACE TABLE susp AS SELECT s.* FROM susp s JOIN ed e USING (stay_id)
               WHERE s.t0 BETWEEN e.intime - INTERVAL 1 HOUR AND e.intime + INTERVAL 24 HOUR""")
flow["suspected_infection"] = n("susp")

# ---------------------------------------------------------------- 3. organ dysfunction within t0 +/- 24 h
items = q(f"SELECT itemid, label, fluid FROM read_csv_auto('{f('hosp', 'd_labitems.csv.gz')}')")
pick = lambda lab: items[(items.label.str.lower() == lab) & (items.fluid.str.lower() == "blood")].itemid.tolist()
LAB = {"lactate": pick("lactate"), "creat": pick("creatinine"), "bili": pick("bilirubin, total"), "plt": pick("platelet count")}
print("lab itemids:", LAB)
allids = ",".join(str(i) for v in LAB.values() for i in v)
con.execute(f"""
CREATE OR REPLACE TABLE labs AS
SELECT l.subject_id::BIGINT subject_id, l.itemid::INT itemid, CAST(l.charttime AS TIMESTAMP) t, TRY_CAST(l.valuenum AS DOUBLE) v
FROM read_csv_auto('{f("hosp", "labevents.csv.gz")}', all_varchar=true) l
WHERE l.itemid::INT IN ({allids}) AND l.subject_id::BIGINT IN (SELECT subject_id FROM ed) AND TRY_CAST(l.valuenum AS DOUBLE) IS NOT NULL""")
case = lambda k: f"itemid IN ({','.join(map(str, LAB[k]))})"
con.execute(f"""
CREATE OR REPLACE TABLE eskd AS SELECT DISTINCT hadm_id FROM read_csv_auto('{f("hosp", "diagnoses_icd.csv.gz")}', all_varchar=true)
WHERE icd_code IN ('N186', '5856') OR icd_code LIKE 'Z992%'""")
con.execute("CREATE OR REPLACE TABLE eskd AS SELECT DISTINCT hadm_id::BIGINT hadm_id FROM eskd")
con.execute(f"""
CREATE OR REPLACE TABLE vitals AS
SELECT v.stay_id::BIGINT stay_id, CAST(v.charttime AS TIMESTAMP) t, TRY_CAST(v.sbp AS DOUBLE) sbp FROM read_csv_auto('{f("ed", "vitalsign.csv.gz")}', all_varchar=true) v
UNION ALL
SELECT t.stay_id::BIGINT, NULL, TRY_CAST(t.sbp AS DOUBLE) FROM read_csv_auto('{f("ed", "triage.csv.gz")}', all_varchar=true) t""")
con.execute(f"""
CREATE OR REPLACE TABLE pressor AS
SELECT subject_id, CAST(charttime AS TIMESTAMP) t FROM read_csv_auto('{f("ed", "pyxis.csv.gz")}') WHERE regexp_matches(lower(name), '{PRESSORS}')
UNION ALL
SELECT subject_id::BIGINT, CAST(starttime AS TIMESTAMP) FROM read_csv_auto('{f("icu", "inputevents.csv.gz")}', all_varchar=true)
 WHERE itemid IN ('221906', '221289', '222315', '221749', '221662')""")
con.execute(f"""
CREATE OR REPLACE TABLE vent AS SELECT subject_id::BIGINT subject_id, CAST(starttime AS TIMESTAMP) t
FROM read_csv_auto('{f("icu", "procedureevents.csv.gz")}', all_varchar=true) WHERE itemid = '225792'""")
con.execute(f"""
CREATE OR REPLACE TABLE od AS
SELECT s.stay_id,
  bool_or(l.{case('lactate')} AND l.v >= 2)                                   AS od_lactate,
  bool_or(l.{case('creat')} AND l.v >= 2 AND k.hadm_id IS NULL)             AS od_creat,
  bool_or(l.{case('bili')} AND l.v >= 2)                                      AS od_bili,
  bool_or(l.{case('plt')} AND l.v < 100)                                      AS od_plt
FROM susp s JOIN ed e USING (stay_id)
LEFT JOIN eskd k ON k.hadm_id = e.hadm_id
LEFT JOIN labs l ON l.subject_id = e.subject_id AND l.t BETWEEN s.t0 - INTERVAL 24 HOUR AND s.t0 + INTERVAL 24 HOUR
GROUP BY s.stay_id""")
con.execute("""
CREATE OR REPLACE TABLE od2 AS
SELECT s.stay_id,
  EXISTS (SELECT 1 FROM vitals v WHERE v.stay_id = s.stay_id AND v.sbp < 90 AND (v.t IS NULL OR v.t BETWEEN s.t0 - INTERVAL 24 HOUR AND s.t0 + INTERVAL 24 HOUR)) od_sbp,
  EXISTS (SELECT 1 FROM pressor p WHERE p.subject_id = e.subject_id AND p.t BETWEEN s.t0 - INTERVAL 24 HOUR AND s.t0 + INTERVAL 24 HOUR) od_pressor,
  EXISTS (SELECT 1 FROM vent x WHERE x.subject_id = e.subject_id AND x.t BETWEEN s.t0 - INTERVAL 24 HOUR AND s.t0 + INTERVAL 24 HOUR) od_vent
FROM susp s JOIN ed e USING (stay_id)""")
con.execute("""
CREATE OR REPLACE TABLE sepsis AS
SELECT s.stay_id, s.t0, o.*, o2.od_sbp, o2.od_pressor, o2.od_vent
FROM susp s JOIN od o USING (stay_id) JOIN od2 o2 USING (stay_id)
WHERE coalesce(o.od_lactate, false) OR coalesce(o.od_creat, false) OR coalesce(o.od_bili, false) OR coalesce(o.od_plt, false)
   OR o2.od_sbp OR o2.od_pressor OR o2.od_vent""")
flow["sepsis_primary"] = n("sepsis")

# ---------------------------------------------------------------- 4. first ECG in the ED window
reports = " || ' | ' || ".join(f"coalesce(report_{i}, '')" for i in range(18))
con.execute(f"""
CREATE OR REPLACE TABLE ecg AS
SELECT subject_id, study_id, cart_id, CAST(ecg_time AS TIMESTAMP) ecg_time,
       TRY_CAST(rr_interval AS DOUBLE) rr, TRY_CAST(qrs_onset AS DOUBLE) qon, TRY_CAST(qrs_end AS DOUBLE) qend,
       TRY_CAST(qrs_axis AS DOUBLE) qrs_axis, TRY_CAST(t_axis AS DOUBLE) t_axis, lower({reports}) rep
FROM read_csv_auto('{f("ecg", "machine_measurements.csv")}', all_varchar=true)
WHERE subject_id::BIGINT IN (SELECT subject_id FROM ed)""")
con.execute("""
CREATE OR REPLACE TABLE ecg1 AS
SELECT * FROM (
  SELECT e.stay_id, g.*, row_number() OVER (PARTITION BY e.stay_id ORDER BY g.ecg_time, g.study_id) rk,
         date_diff('minute', e.intime, g.ecg_time) AS ecg_min_from_arrival
  FROM ed e JOIN ecg g ON g.subject_id = e.subject_id
   AND g.ecg_time BETWEEN e.intime - INTERVAL 1 HOUR AND e.outtime
  WHERE e.stay_id IN (SELECT stay_id FROM sepsis)) WHERE rk = 1""")
flow["sepsis_with_ed_ecg"] = n("ecg1")
con.execute("DELETE FROM ecg1 WHERE regexp_matches(rep, 'pace[dm ]|paced|pacemaker|pacing')"); flow["not_paced"] = n("ecg1")
con.execute("""DELETE FROM ecg1 WHERE qrs_axis IS NULL OR t_axis IS NULL OR qrs_axis NOT BETWEEN -180 AND 360
               OR t_axis NOT BETWEEN -180 AND 360"""); flow["valid_axes"] = n("ecg1")

# ---------------------------------------------------------------- 5. assemble, outcomes, covariates
d = q("""
SELECT e.*, s.t0, s.od_lactate, s.od_creat, s.od_bili, s.od_plt, s.od_sbp, s.od_pressor, s.od_vent,
       g.study_id, g.cart_id, g.ecg_time, g.ecg_min_from_arrival, g.rr, g.qon, g.qend, g.qrs_axis, g.t_axis, g.rep,
       a.deathtime, a.hospital_expire_flag, a.dischtime
FROM ed e JOIN sepsis s USING (stay_id) JOIN ecg1 g USING (stay_id) LEFT JOIN adm a USING (hadm_id)""")
d = d.sort_values(["subject_id", "intime"]); flow["first_visit_per_patient"] = int(d.subject_id.nunique())
d["visit_rank"] = d.groupby("subject_id").cumcount() + 1

diff = (d.qrs_axis - d.t_axis).abs(); d["fqrst"] = diff.where(diff <= 180, 360 - diff)
# limb-lead (incl. generalized) low voltage is the primary definition; any low-voltage statement, including precordial-only, is secondary
d["low_volt"] = d.rep.str.contains(r"low qrs voltages in limb leads|low voltage, extremity|generalized low qrs voltage", regex=True)
d["low_volt_any"] = d.rep.str.contains(r"low qrs voltage|low voltage", regex=True)
d["afib"] = d.rep.str.contains(r"atrial fibrillation|atrial flutter", regex=True)
d["bbb"] = d.rep.str.contains(r"(?<!incomplete )(?:left|right) bundle branch block", regex=True)
d["hr_ecg"] = 60000 / d.rr.where(d.rr.between(200, 3000))
d["qrsd"] = (d.qend - d.qon).where(lambda s: s.between(40, 250))
d["female"] = d.gender == "F"
death = pd.to_datetime(d.deathtime).fillna(pd.to_datetime(d.dod))
d["days_to_death"] = (death - d.intime).dt.total_seconds() / 86400
d["death30"] = d.days_to_death.le(30).fillna(False)
d["death_hosp"] = d.hospital_expire_flag.fillna(0).astype(int) == 1

tri = q(f"""SELECT stay_id::BIGINT stay_id, TRY_CAST(temperature AS DOUBLE) temp, TRY_CAST(heartrate AS DOUBLE) hr, TRY_CAST(resprate AS DOUBLE) rr_tri,
           TRY_CAST(o2sat AS DOUBLE) spo2, TRY_CAST(sbp AS DOUBLE) sbp, TRY_CAST(acuity AS DOUBLE) acuity
           FROM read_csv_auto('{f("ed", "triage.csv.gz")}', all_varchar=true)""")
d = d.merge(tri, on="stay_id", how="left")
for k in ["lactate", "creat"]:
    first = q(f"""SELECT e.stay_id, arg_min(l.v, l.t) v FROM ed e JOIN labs l ON l.subject_id = e.subject_id
                 AND l.t BETWEEN e.intime AND e.intime + INTERVAL 6 HOUR WHERE l.{case(k)} GROUP BY e.stay_id""")
    d = d.merge(first.rename(columns={"v": f"{k}_6h"}), on="stay_id", how="left")
icu = q(f"""SELECT e.stay_id, min(CAST(i.intime AS TIMESTAMP)) icu_in FROM ed e JOIN read_csv_auto('{f("icu", "icustays.csv.gz")}', all_varchar=true) i
           ON i.hadm_id::BIGINT = e.hadm_id GROUP BY e.stay_id""")
d = d.merge(icu, on="stay_id", how="left")
d["icu48"] = ((pd.to_datetime(d.icu_in) - d.intime).dt.total_seconds() / 3600).le(48).fillna(False)
pr = q("""SELECT e.stay_id, min(p.t) pr_t FROM ed e JOIN pressor p ON p.subject_id = e.subject_id
          AND p.t BETWEEN e.intime AND e.intime + INTERVAL 48 HOUR GROUP BY e.stay_id""")
d = d.merge(pr, on="stay_id", how="left"); d["pressor48"] = d.pr_t.notna()

# Charlson comorbidity index (Quan 2005 coding, comorbidity points only; age is modelled separately)
dx = q(f"""SELECT hadm_id::BIGINT hadm_id, icd_code, icd_version::INT v FROM read_csv_auto('{f("hosp", "diagnoses_icd.csv.gz")}', all_varchar=true)
          WHERE hadm_id::BIGINT IN (SELECT hadm_id FROM ed)""")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charlson import charlson_index, sepsis_icd
cci = dx.groupby("hadm_id").apply(lambda g: charlson_index(g.icd_code, g.v), include_groups=False).rename("cci")
sic = dx.groupby("hadm_id").apply(lambda g: sepsis_icd(g.icd_code, g.v), include_groups=False).rename("sepsis_icd")
d = d.merge(cci, on="hadm_id", how="left").merge(sic, on="hadm_id", how="left")
d["cci"] = d.cci.fillna(0); d["sepsis_icd"] = d.sepsis_icd.astype("boolean").fillna(False).astype(bool)

keep = ["subject_id", "hadm_id", "stay_id", "visit_rank", "intime", "age", "female", "arrival_transport", "t0", "ecg_min_from_arrival", "cart_id",
        "fqrst", "qrs_axis", "t_axis", "low_volt", "low_volt_any", "afib", "bbb", "hr_ecg", "qrsd", "temp", "hr", "rr_tri", "spo2", "sbp", "acuity",
        "lactate_6h", "creat_6h", "cci", "od_lactate", "od_creat", "od_bili", "od_plt", "od_sbp", "od_pressor", "od_vent",
        "death30", "death_hosp", "icu48", "pressor48", "sepsis_icd", "days_to_death"]
d[keep].to_parquet(os.path.join(W, "cohort.parquet"), index=False)
flow["deaths_30d_first_visit"] = int(d[d.visit_rank == 1].death30.sum())

# aggregate checks that are safe to share: matched low-voltage phrases and ECG timing
lines = q(f"""SELECT lower(trim(x)) phrase, count(*) n FROM (
             SELECT unnest([{', '.join(f'report_{i}' for i in range(18))}]) x
             FROM read_csv_auto('{f("ecg", "machine_measurements.csv")}', all_varchar=true)
             WHERE study_id IN (SELECT study_id FROM ecg1)) WHERE regexp_matches(lower(x), 'volt|pace|fibril|flutter|bundle') GROUP BY 1 ORDER BY 2 DESC""")
lines = lines[lines.n >= SMALL]; lines.to_csv(os.path.join(O, "check_report_phrases.csv"), index=False)
timing = d[d.visit_rank == 1].ecg_min_from_arrival.describe(percentiles=[.1, .25, .5, .75, .9]).round(1)
timing.to_csv(os.path.join(O, "check_ecg_timing_minutes.csv"))
json.dump({k: (v if v >= SMALL else "<10") for k, v in flow.items()}, open(os.path.join(O, "flow.json"), "w"), indent=1)
print(json.dumps(flow, indent=1))
