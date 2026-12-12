#!/usr/bin/env python3
"""
Download ONLY the MIMIC-IV-ECG WFDB (.hea and .dat) waveform files needed for
Scenario A validation (stratified sample or full first-visit sepsis cohort).

Run locally on the investigator's computer ONLY (PhysioNet credentialed access):
    python scripts/waveform/01_download_wfdb_waveforms.py D:/mimic work --mode sample
    python scripts/waveform/01_download_wfdb_waveforms.py D:/mimic work --mode full
"""

import argparse
import getpass
import os
import sys
import duckdb
import numpy as np
import pandas as pd
import requests


BASE = "https://physionet.org/files/mimic-iv-ecg/1.0"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download required MIMIC-IV-ECG WFDB waveforms.")
    parser.add_argument("mimic_dir", help="Local MIMIC root directory (e.g. D:/mimic)")
    parser.add_argument("work_dir", help="Local work directory containing cohort.parquet")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample",
                        help="'sample' = all statement-positive + equal random negative (~1,300 ECGs); 'full' = all 11,343 first-visit ECGs")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cohort_path = os.path.join(args.work_dir, "cohort.parquet")
    duck_path = os.path.join(args.work_dir, "mimic.duckdb")
    rec_path = os.path.join(args.mimic_dir, "ecg", "record_list.csv")
    if not os.path.exists(cohort_path) or not os.path.exists(rec_path) or not os.path.exists(duck_path):
        print(f"[ERROR] Gerekli dosya eksik: {cohort_path}, {duck_path} veya {rec_path}")
        return 1

    d0 = pd.read_parquet(cohort_path)
    d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)
    con = duckdb.connect(duck_path, read_only=True)
    ecg_map = con.execute("SELECT stay_id::BIGINT AS stay_id, study_id::BIGINT AS study_id FROM ecg1").df()
    con.close()
    d = d.merge(ecg_map, on="stay_id", how="inner")
    recs = pd.read_csv(rec_path, usecols=["study_id", "path"])
    recs["study_id"] = recs["study_id"].astype("int64")
    m = d.merge(recs, on="study_id", how="inner")

    if args.mode == "sample":
        rng = np.random.default_rng(args.seed)
        pos = m[m["low_volt"].astype(int) == 1]
        neg = m[m["low_volt"].astype(int) == 0]
        n_neg = min(len(neg), len(pos))
        neg_idx = rng.choice(neg.index.values, size=n_neg, replace=False)
        target = pd.concat([pos, neg.loc[neg_idx]], ignore_index=True)
        print(f"[INFO] Sample modu: {len(pos)} pozitif + {n_neg} negatif = {len(target)} EKG indirilecek.")
    else:
        target = m
        print(f"[INFO] Full modu: {len(target)} ilk acil EKG indirilecek.")

    user = input("PhysioNet username: ").strip()
    pw = getpass.getpass("PhysioNet password (not shown): ")
    sess = requests.Session()
    sess.auth = (user, pw)
    sess.headers["User-Agent"] = "Wget/1.21"

    ecg_root = os.path.join(args.mimic_dir, "ecg")
    done, skipped, failed = 0, 0, 0
    for idx, rel_base in enumerate(target["path"].astype(str), start=1):
        for ext in (".hea", ".dat"):
            rel = rel_base + ext
            out = os.path.join(ecg_root, rel.replace("/", os.sep))
            if os.path.exists(out) and os.path.getsize(out) > 0:
                skipped += 1
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            url = f"{BASE}/{rel}"
            try:
                r = sess.get(url, timeout=60)
                if r.status_code == 200:
                    with open(out, "wb") as f:
                        f.write(r.content)
                    done += 1
                else:
                    failed += 1
            except Exception:
                failed += 1
        if idx % 100 == 0 or idx == len(target):
            print(f"\r[{idx}/{len(target)}] indirildi={done} atlandı={skipped} hata={failed}", end="", flush=True)
    print("\n[OK] WFDB indirme tamamlandı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
