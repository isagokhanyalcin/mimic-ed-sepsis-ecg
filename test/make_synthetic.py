"""Synthetic MIMIC-like files (random, no real data) to test the pipeline end to end."""
import os, sys, numpy as np, pandas as pd
M = sys.argv[1]; rng = np.random.default_rng(1)
for s in ["ecg", "ed", "hosp", "icu"]: os.makedirs(f"{M}/{s}", exist_ok=True)
N = 6000
subj = np.arange(10000000, 10000000 + N)
base = pd.Timestamp("2150-01-01")
pat = pd.DataFrame({"subject_id": subj, "gender": rng.choice(["M", "F"], N), "anchor_age": rng.integers(18, 91, N), "anchor_year": 2150,
                    "anchor_year_group": "2011 - 2013", "dod": None})
stays = []
for i, s in enumerate(subj):
    for k in range(rng.integers(1, 3)):
        t = base + pd.Timedelta(days=int(rng.integers(0, 3000)), minutes=int(rng.integers(0, 1440)))
        stays.append((s, 20000000 + len(stays) if rng.random() < .8 else np.nan, 30000000 + len(stays), t, t + pd.Timedelta(hours=float(rng.uniform(2, 12)))))
ed = pd.DataFrame(stays, columns=["subject_id", "hadm_id", "stay_id", "intime", "outtime"])
ed["gender"] = "M"; ed["race"] = "X"; ed["arrival_transport"] = "AMBULANCE"; ed["disposition"] = np.where(ed.hadm_id.notna(), "ADMITTED", "HOME")
ed.to_csv(f"{M}/ed/edstays.csv.gz", index=False)
sep = rng.random(len(ed)) < .4
# outcome depends on a latent severity and on the angle
sev = rng.normal(0, 1, len(ed)); ang_q = rng.normal(30, 60, len(ed)); ang_t = ang_q - rng.normal(0, 40, len(ed)) - 30 * (sev > 1)
death = rng.random(len(ed)) < 1 / (1 + np.exp(-(-2.5 + 0.8 * sev + 0.01 * np.abs(ang_q - ang_t))))
pat = pat.set_index("subject_id"); pat["dod"] = pat["dod"].astype(object)
for (s, it, d) in zip(ed.subject_id, ed.intime, death & sep):
    if d: pat.loc[s, "dod"] = (it + pd.Timedelta(days=int(rng.integers(1, 40)))).date()
pat.reset_index().to_csv(f"{M}/hosp/patients.csv.gz", index=False)
adm = ed[ed.hadm_id.notna()][["subject_id", "hadm_id", "intime", "outtime"]].rename(columns={"intime": "admittime", "outtime": "edouttime"})
adm["dischtime"] = adm.admittime + pd.Timedelta(days=5); adm["deathtime"] = pd.NaT; adm["admission_location"] = "EMERGENCY ROOM"
adm["hospital_expire_flag"] = 0; adm.to_csv(f"{M}/hosp/admissions.csv.gz", index=False)
mic = ed[sep][["subject_id", "hadm_id", "intime"]].assign(charttime=lambda x: x.intime + pd.Timedelta(minutes=30), chartdate=lambda x: x.intime.dt.date,
                                                     spec_type_desc="BLOOD CULTURE", micro_specimen_id=1)
mic.drop(columns="intime").to_csv(f"{M}/hosp/microbiologyevents.csv.gz", index=False)
py = ed[sep][["subject_id", "stay_id", "intime"]].assign(charttime=lambda x: x.intime + pd.Timedelta(minutes=60), name="Ceftriaxone 1 g", med_rn=1, gsn_rn=1, gsn=1)
pr = ed[sep & (sev > 1.2)][["subject_id", "stay_id", "intime"]].assign(charttime=lambda x: x.intime + pd.Timedelta(minutes=90), name="Norepinephrine", med_rn=1, gsn_rn=1, gsn=1)
pd.concat([py, pr]).drop(columns="intime").to_csv(f"{M}/ed/pyxis.csv.gz", index=False)
pd.DataFrame(columns=["subject_id", "hadm_id", "emar_id", "charttime", "medication", "event_txt"]).to_csv(f"{M}/hosp/emar.csv.gz", index=False)
pd.DataFrame(columns=["subject_id", "hadm_id", "starttime", "drug", "route"]).to_csv(f"{M}/hosp/prescriptions.csv.gz", index=False)
pd.DataFrame({"itemid": [50813, 50912, 50885, 51265], "label": ["Lactate", "Creatinine", "Bilirubin, Total", "Platelet Count"], "fluid": "Blood",
              "category": "Chemistry"}).to_csv(f"{M}/hosp/d_labitems.csv.gz", index=False)
lab = []
for (s, h, it, sv) in zip(ed.subject_id, ed.hadm_id, ed.intime, sev):
    t = it + pd.Timedelta(minutes=45)
    lab += [(s, h, 50813, t, max(0.5, 1.8 + 0.9 * sv + rng.normal(0, .5))), (s, h, 50912, t, max(.3, 1.1 + 0.4 * sv + rng.normal(0, .4))), (s, h, 50885, t, .8), (s, h, 51265, t, 220)]
pd.DataFrame(lab, columns=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"]).to_csv(f"{M}/hosp/labevents.csv.gz", index=False)
pd.DataFrame({"subject_id": ed.subject_id, "hadm_id": ed.hadm_id, "seq_num": 1, "icd_code": np.where(sep, "A419", "I10"), "icd_version": 10}).dropna().to_csv(
    f"{M}/hosp/diagnoses_icd.csv.gz", index=False)
tri = pd.DataFrame({"subject_id": ed.subject_id, "stay_id": ed.stay_id, "temperature": rng.normal(99, 1.5, len(ed)).round(1),
                    "heartrate": (95 + 15 * sev + rng.normal(0, 12, len(ed))).round(), "resprate": rng.integers(14, 30, len(ed)), "o2sat": rng.integers(88, 100, len(ed)),
                    "sbp": (125 - 20 * sev + rng.normal(0, 15, len(ed))).round(), "dbp": 70, "pain": 0, "acuity": rng.integers(1, 4, len(ed)), "chiefcomplaint": "x"})
tri.loc[rng.random(len(tri)) < .05, "sbp"] = np.nan; tri.to_csv(f"{M}/ed/triage.csv.gz", index=False)
tri[["subject_id", "stay_id"]].assign(charttime=ed.intime + pd.Timedelta(hours=1), sbp=tri.sbp - 5, temperature=None, heartrate=None).to_csv(f"{M}/ed/vitalsign.csv.gz", index=False)
pd.DataFrame(columns=["subject_id", "stay_id", "seq_num", "icd_code", "icd_version", "icd_title"]).to_csv(f"{M}/ed/diagnosis.csv.gz", index=False)
icu = ed[sep & (sev > .8) & ed.hadm_id.notna()][["subject_id", "hadm_id", "intime"]].assign(stay_id=1, intime=lambda x: x.intime + pd.Timedelta(hours=8), outtime=lambda x: x.intime + pd.Timedelta(days=2))
icu.to_csv(f"{M}/icu/icustays.csv.gz", index=False)
pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id", "starttime", "itemid"]).to_csv(f"{M}/icu/inputevents.csv.gz", index=False)
pd.DataFrame(columns=["subject_id", "hadm_id", "stay_id", "starttime", "itemid"]).to_csv(f"{M}/icu/procedureevents.csv.gz", index=False)
ecg = pd.DataFrame({"subject_id": ed.subject_id, "study_id": 40000000 + np.arange(len(ed)), "cart_id": rng.integers(1, 9, len(ed)),
                    "ecg_time": ed.intime + pd.to_timedelta(rng.integers(-30, 90, len(ed)), unit="m"), "bandwidth": "0.05-150", "filtering": "60 Hz",
                    "rr_interval": (60000 / (95 + 15 * sev + rng.normal(0, 10, len(ed))).clip(40, 180)).round(), "p_onset": 40, "p_end": 140, "qrs_onset": 200, "qrs_end": 200 + rng.integers(80, 160, len(ed)),
                    "t_end": 600, "p_axis": 50, "qrs_axis": ang_q.round(), "t_axis": ang_t.round()})
for i in range(18): ecg[f"report_{i}"] = ""
ecg["report_0"] = np.where(rng.random(len(ed)) < .1, "Atrial fibrillation", "Sinus rhythm")
ecg["report_1"] = np.where(rng.random(len(ed)) < .05, "Low QRS voltages in limb leads", "")
ecg["report_2"] = np.where(rng.random(len(ed)) < .02, "Ventricular paced rhythm", "")
ecg.loc[rng.random(len(ecg)) < .01, "t_axis"] = 29999
ecg.to_csv(f"{M}/ecg/machine_measurements.csv", index=False)
print("synthetic files written", len(ed), "stays")
