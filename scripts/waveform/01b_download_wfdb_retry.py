#!/usr/bin/env python3
"""
Retry-safe downloader for the MIMIC-IV-ECG WFDB files of the first-visit sepsis cohort.

Same files as 01_download_wfdb_waveforms.py --mode full, but:
  - retries each file up to 6 times with increasing waits on 429 (too many requests), 5xx and network errors
  - uses 4 parallel connections (PhysioNet tolerates a few; raise --workers only if errors stay at 0)
  - skips files already on disk, so it can be stopped and restarted at any time
  - prints why files failed (HTTP status counts) at the end

Run locally (PhysioNet username and password are asked in the terminal and never stored):
    python scripts/waveform/01b_download_wfdb_retry.py D:/mimic work
"""
import argparse, getpass, os, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import duckdb
import pandas as pd
import requests

BASE = "https://physionet.org/files/mimic-iv-ecg/1.0"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mimic_dir"); ap.add_argument("work_dir")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    d0 = pd.read_parquet(os.path.join(a.work_dir, "cohort.parquet"))
    d = d0[d0.visit_rank == 1][["stay_id"]].copy()
    con = duckdb.connect(os.path.join(a.work_dir, "mimic.duckdb"), read_only=True)
    m = con.execute("SELECT stay_id::BIGINT stay_id, study_id::BIGINT study_id FROM ecg1").df(); con.close()
    d = d.merge(m, on="stay_id")
    recs = pd.read_csv(os.path.join(a.mimic_dir, "ecg", "record_list.csv"), usecols=["study_id", "path"])
    d = d.merge(recs.astype({"study_id": "int64"}), on="study_id")
    root = os.path.join(a.mimic_dir, "ecg")
    todo = []
    for p in d.path.astype(str):
        for ext in (".hea", ".dat"):
            out = os.path.join(root, (p + ext).replace("/", os.sep))
            if not (os.path.exists(out) and os.path.getsize(out) > 0):
                todo.append((p + ext, out))
    print(f"[INFO] {len(d)} EKG; eksik dosya: {len(todo)}")
    if not todo:
        print("[OK] Tüm dosyalar zaten inmiş."); return 0

    user = input("PhysioNet username: ").strip()
    pw = getpass.getpass("PhysioNet password (not shown): ")
    sess = requests.Session(); sess.auth = (user, pw)
    sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=a.workers, pool_maxsize=a.workers))

    def fetch(rel, out):
        last = "?"
        for k in range(6):
            try:
                r = sess.get(f"{BASE}/{rel}", timeout=60)
                if r.status_code == 200:
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    tmp = out + ".part"
                    with open(tmp, "wb") as f: f.write(r.content)
                    os.replace(tmp, out)
                    return "ok"
                last = str(r.status_code)
                if r.status_code in (401, 403):
                    return last            # wrong credentials or no access: retrying will not help
            except requests.RequestException as e:
                last = type(e).__name__
            time.sleep(min(60, 2 ** k * 3))
        return last

    stat = Counter(); t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, rel, out) for rel, out in todo]
        for i, f in enumerate(as_completed(futs), 1):
            stat[f.result()] += 1
            if stat["401"] + stat["403"] >= 20:
                print("\n[HATA] PhysioNet erişimi reddediliyor (401/403). Kullanıcı adı/şifreyi ve MIMIC-IV-ECG erişiminizi kontrol edin.")
                ex.shutdown(cancel_futures=True); break
            if i % 200 == 0 or i == len(todo):
                print(f"\r[{i}/{len(todo)}] {dict(stat)}  {(time.time() - t0) / 60:.1f} dk", end="", flush=True)
    print(f"\n[BİTTİ] {dict(stat)}. Hata kaldıysa aynı komutu tekrar çalıştırın; inenler atlanır.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
