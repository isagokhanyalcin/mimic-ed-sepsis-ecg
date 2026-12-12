# Low QRS voltage and the frontal QRS-T angle on the first emergency department ECG and 30-day mortality in sepsis (MIMIC-IV-ED)

Analysis code for the cohort study by Yalçın, Hatip, Oğuzlar and Uyan (Süleyman Demirel University and Isparta City Hospital, Isparta, Türkiye).

The study uses MIMIC-IV v3.1, MIMIC-IV-ED v2.2 and MIMIC-IV-ECG v1.0 from PhysioNet. These are credentialed datasets and are **not** included here. Nothing in this repository contains row-level data.

## Status
Manuscript in submission (December 2026). The `results/` folder holds the aggregate output behind every number in the manuscript and supplement: the main analyses, the review analyses (`rev_` and `rev2_` files), the waveform analyses (`results/waveform_full/`) and the final tables (`results/final/`).

## Requirements
Python 3.12 or later, then `pip install -r requirements.txt`.

## Steps (run on your own computer, with your own PhysioNet credentials)
```
python scripts/00_download.py D:/mimic                      # asks for your PhysioNet username and password
python scripts/01_build_cohort.py D:/mimic work results      # builds work/cohort.parquet (row-level, keep private)
python scripts/02_analysis.py work results                   # main and secondary analyses, aggregate tables only
python scripts/03_lowvoltage_extra.py work results           # additional low-voltage analyses
python scripts/05_revision_analyses.py work results           # interactions, spline tests, triage model, Cox, imputation checks
python scripts/06_revision2_analyses.py work results          # DeLong CIs, triage + ECG base model, bounded imputation
python scripts/04_figures.py results figures                 # manuscript figures from the aggregate tables
python scripts/09_final_tables.py work results/final          # final tables: bounded imputation as primary, standardized risks, sepsis-criteria and timing checks
```

### Waveform analyses (MIMIC-IV-ECG raw signals)
```
python scripts/waveform/01_download_wfdb_waveforms.py D:/mimic work --mode full    # downloads the WFDB files of the cohort's ECGs (asks for PhysioNet credentials)
python scripts/waveform/01b_download_wfdb_retry.py D:/mimic work                   # retries failed downloads with back-off
python scripts/waveform/08_full_cohort_analysis.py D:/mimic work results/waveform_full
```
`02_wfdb_low_voltage_and_spatial.py` holds the signal processing (filtering, median beat, peak-to-peak QRS amplitude per lead, Kors-matrix spatial QRS-T angle) that `08_full_cohort_analysis.py` imports. Measurements are cached in `work/` and never exported. Outputs: agreement between the device low-voltage statement and measured amplitude (`A1`), mortality models for statement and measured low voltage (`A2`), frontal versus spatial QRS-T angle (`A3`), measurement coverage (`A4`) and the comparison of included patients with those without an ED ECG (`B1`).
`charlson.py` holds the Quan ICD-9/ICD-10 Charlson coding and the ICD sepsis codes.

## Results
`results/` contains the aggregate output used in the manuscript: counts, medians and model estimates. Every cell with fewer than 10 patients is shown as "<10", as recommended for MIMIC.

## Dry run without real data
`python test/make_synthetic.py syn` creates random files with the MIMIC column layout, so the pipeline can be tested without access to the data.

## Protocol
`protocol/protocol.md` is the analysis protocol (version 1.0) written before the outcome analysis.

## License
MIT
