# Low QRS voltage and the frontal QRS-T angle on the first emergency department ECG and 30-day mortality in sepsis (MIMIC-IV-ED)

Analysis code for the cohort study by Yalçın, Hatip, Oğuzlar and Uyan (Süleyman Demirel University and Isparta City Hospital, Isparta, Türkiye).

The study uses MIMIC-IV v3.1, MIMIC-IV-ED v2.2 and MIMIC-IV-ECG v1.0 from PhysioNet. These are credentialed datasets and are **not** included here. Nothing in this repository contains row-level data.

## Status
Manuscript submitted to *Internal and Emergency Medicine* (December 2026). The `results/` folder holds the aggregate output behind every number in the manuscript and supplement, including the two rounds of review analyses (`rev_` and `rev2_` files).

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
```
`charlson.py` holds the Quan ICD-9/ICD-10 Charlson coding and the ICD sepsis codes.

## Results
`results/` contains the aggregate output used in the manuscript: counts, medians and model estimates. Every cell with fewer than 10 patients is shown as "<10", as recommended for MIMIC.

## Dry run without real data
`python test/make_synthetic.py syn` creates random files with the MIMIC column layout, so the pipeline can be tested without access to the data.

## Protocol
`protocol/protocol.md` is the analysis protocol (version 1.0) written before the outcome analysis.

## License
MIT
