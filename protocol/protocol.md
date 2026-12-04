**Study protocol, version 1.0 (4 December 2026)**

# Frontal QRS-T angle and low QRS voltage on the first emergency department ECG and 30-day mortality in sepsis: a MIMIC-IV-ED cohort study

**Investigators:** İsa Gökhan Yalçın (principal investigator), Ahmet Yunus Hatip, Furkan Çağrı Oğuzlar. Department of Emergency Medicine, Süleyman Demirel University, Isparta, Türkiye.

**Data:** MIMIC-IV v3.1, MIMIC-IV-ED v2.2 and MIMIC-IV-ECG v1.0 (PhysioNet credentialed access; data use agreement signed by the principal investigator).

**Reporting guideline:** STROBE for cohort studies, with the RECORD extension for routinely collected data.

# 1. Background and rationale

A wide frontal QRS-T angle is associated with all-cause and cardiac mortality in many populations, and it can be read from any automated ECG report. In sepsis, the evidence is limited to small single-centre studies, and most concern COVID-19. Low QRS voltage was associated with hospital mortality in a recent cohort of 432 patients with sepsis, and a larger emergency department study linked atrial fibrillation and QT prolongation, but not the QRS-T angle, with poor outcomes.

Our two PTB-XL+ studies showed that the frontal angle from automated reports agrees between programs on average but not for every tracing, that its upper normal limit (about 67° to 69°) lies far below the usual 90° cut-off, and that measured and statement-based low voltage identify different ECGs. MIMIC-IV-ECG links machine measurements and machine statements to emergency department visits and outcomes, which allows us to test whether these simple ECG markers carry prognostic information in sepsis.

# 2. Objectives

**Primary.** To estimate the association between the frontal QRS-T angle on the first emergency department ECG and 30-day all-cause mortality in adults with sepsis, adjusted for age, sex, illness severity and comorbidity.

**Secondary.**

1. To estimate the association of low QRS voltage (machine statement) with 30-day mortality.
2. To assess whether the angle adds discrimination to a baseline model of age, sex, triage vital signs, lactate and comorbidity.
3. To compare the conventional 90° cut-off with the age- and sex-specific upper reference limits derived in PTB-XL+.
4. To explore in-hospital mortality, ICU admission within 48 hours and vasopressor use as secondary outcomes.

# 3. Design and setting

Retrospective cohort study of emergency department visits at Beth Israel Deaconess Medical Center, Boston, 2011 to 2019, using de-identified public data. No new data are collected. Ethics: the MIMIC databases were approved by the BIDMC institutional review board with a waiver of consent; local ethics committee approval is not required for de-identified public data (to be confirmed with the SDÜ ethics committee and stated in the manuscript).

# 4. Population

**Inclusion.**

1. Emergency department stay in MIMIC-IV-ED (edstays), age ≥ 18 years at the visit.
2. Admitted to the hospital from the emergency department (non-missing hadm_id). This restriction ensures complete follow-up for mortality, because out-of-hospital deaths in MIMIC-IV are captured for one year after the last hospital discharge.
3. Sepsis, defined in section 5.
4. At least one 12-lead ECG in MIMIC-IV-ECG recorded within the exposure window (section 6).

**Exclusion.**

1. ECG with paced rhythm (machine statement containing "pace" or "paced").
2. Missing QRS or T axis, or axis values outside −180° to 360° (device error codes).
3. Transfers in from another hospital, if identifiable from arrival_transport or admission location.

**Unit of analysis.** First qualifying emergency department visit per patient. Later visits are used only in a sensitivity analysis.

# 5. Sepsis definition

**Primary definition (adapted Sepsis-3 / CDC Adult Sepsis Event for the emergency department).** Both of:

1. **Suspected infection:** a blood culture collected (microbiologyevents, spec_type_desc containing "BLOOD CULTURE") and a systemic antibiotic given (ED pyxis or hospital emar/prescriptions), with the antibiotic within 72 hours after the culture or the culture within 24 hours after the antibiotic. The earlier of the two defines time zero. Time zero must fall between ED arrival and 24 hours after ED arrival.
2. **Acute organ dysfunction** within −24 to +24 hours of time zero, at least one of:
   - lactate ≥ 2.0 mmol/L;
   - systolic blood pressure < 90 mmHg (triage or ED vital signs) or vasopressor start;
   - creatinine ≥ 2.0 mg/dL (excluding patients with end-stage kidney disease);
   - total bilirubin ≥ 2.0 mg/dL;
   - platelet count < 100 × 10⁹/L;
   - invasive mechanical ventilation start.

**Alternative definition (sensitivity).** ICD-9/ICD-10 sepsis codes (Angus implicit or explicit codes; explicit codes 995.91, 995.92, 785.52, A40–A41, R65.20, R65.21) in the hospital discharge diagnoses of the linked admission.

# 6. Exposure

**ECG selection.** The first diagnostic 12-lead ECG with ecg_time from 1 hour before ED arrival (intime) to ED departure (outtime). The 1-hour margin accounts for clock differences between ECG carts and the hospital system. Sensitivity analysis: ECGs within 3 hours of arrival only.

**Frontal QRS-T angle.** |qrs_axis − t_axis| from machine_measurements, folded to 0°–180° (360° minus the difference when it exceeds 180°). Analysed:

- continuously, per 10° and with restricted cubic splines (4 knots);
- in categories ≤ 45°, > 45° to ≤ 90°, > 90°;
- dichotomised at the age- and sex-specific 97.5th percentile from PTB-XL+ (Paper 1, Table 5).

**Low QRS voltage.** Machine statement in report_0 to report_17 matching "low QRS voltage" or "low voltage" (case-insensitive; the full list of matched phrases will be tabulated and reviewed before analysis). Optional sensitivity analysis: amplitude-defined low voltage from the downloaded waveforms of included ECGs (peak-to-peak < 0.5 mV in all limb leads).

**Other ECG variables.** Heart rate (60000 / rr_interval), QRS duration (qrs_end − qrs_onset), atrial fibrillation or flutter and bundle branch block (machine statements), cart manufacturer group (cart_id).

# 7. Outcomes

**Primary.** All-cause death within 30 days of ED arrival (patients.dod, admissions.deathtime).

**Secondary.** In-hospital death; ICU admission within 48 hours of ED arrival (icustays.intime); vasopressor use within 48 hours (inputevents: norepinephrine, epinephrine, vasopressin, phenylephrine, dopamine).

# 8. Covariates

Prespecified, measured before or at the ECG:

- age, sex;
- triage heart rate, respiratory rate, systolic blood pressure, temperature, oxygen saturation, ESI acuity;
- lactate and creatinine (first value within 6 hours of ED arrival);
- Charlson comorbidity index from ICD codes of the index admission;
- heart rate and QRS duration from the ECG;
- atrial fibrillation or flutter on the ECG.

# 9. Statistical analysis

**Descriptive.** Characteristics by angle category and by survival; medians (IQR) and counts (%).

**Primary model.** Multivariable logistic regression for 30-day mortality, with the angle per 10° and the covariates in section 8. Results as odds ratios with 95% CIs. Cox regression with censoring at day 30 as a check. Non-linearity examined with restricted cubic splines.

**Discrimination and added value.** AUC of the baseline model with and without the angle (DeLong test), calibration slope and intercept, and decision curve analysis. Internal validation with 200 bootstrap resamples for optimism correction.

**Cut-offs.** Sensitivity, specificity and adjusted odds ratios for > 90° and for the PTB-XL+ age- and sex-specific limits.

**Missing data.** Multiple imputation by chained equations (20 imputations) for laboratory and vital sign covariates; complete-case analysis as sensitivity.

**Subgroups.** QRS duration < 120 vs ≥ 120 ms; atrial fibrillation or flutter vs sinus rhythm; age < 65 vs ≥ 65 years; septic shock (vasopressor or lactate ≥ 4) vs not.

**Sensitivity analyses.** ICD-based sepsis definition; ECG within 3 hours; all visits per patient with cluster-robust standard errors; exclusion of patients with bundle branch block; complete cases.

**Sample size.** MIMIC-IV-ED contains about 425,000 ED stays. We expect several thousand sepsis visits with an ECG; with an expected 30-day mortality of 10% to 20%, at least 300 deaths allow about 15 events per variable for 20 parameters.

# 10. Data governance

The PhysioNet credentialed data use agreement prohibits sharing the data with third parties, including online large language model services. All data processing will run on the principal investigator's own computer. AI assistance is limited to writing analysis code that the investigator runs locally. Only aggregate results leave the computer, and every table that leaves it suppresses cells with fewer than 10 patients, as recommended for MIMIC. No row-level data, free-text report lines or identifiers will be shared or published.

# 11. Software

Python 3 with DuckDB, pandas, statsmodels, scikit-learn and lifelines, version-pinned in requirements.txt. The analysis code will be published on GitHub without data.

# 12. Timeline

1. Week 1: data download, cohort build, flow chart, data quality checks.
2. Week 2: primary and secondary analyses.
3. Week 3–4: manuscript draft.
