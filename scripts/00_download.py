"""Download the MIMIC files needed for Paper 3 from PhysioNet (credentialed access).

Run on your own computer:  python 00_download.py D:/mimic
Your PhysioNet username and password are asked for in the terminal; they are not stored or sent anywhere else.
Files that already exist with the right size are skipped, so the script can be re-run after an interruption.
"""
import getpass, os, sys, requests

DEST = sys.argv[1] if len(sys.argv) > 1 else "mimic"
BASE = "https://physionet.org/files"
FILES = [
    # MIMIC-IV-ECG v1.0 (no waveforms needed)
    "mimic-iv-ecg/1.0/machine_measurements.csv",
    "mimic-iv-ecg/1.0/machine_measurements_data_dictionary.csv",
    "mimic-iv-ecg/1.0/record_list.csv",
    # MIMIC-IV-ED v2.2
    "mimic-iv-ed/2.2/ed/edstays.csv.gz",
    "mimic-iv-ed/2.2/ed/triage.csv.gz",
    "mimic-iv-ed/2.2/ed/vitalsign.csv.gz",
    "mimic-iv-ed/2.2/ed/pyxis.csv.gz",
    "mimic-iv-ed/2.2/ed/diagnosis.csv.gz",
    # MIMIC-IV v3.1 hosp
    "mimiciv/3.1/hosp/patients.csv.gz",
    "mimiciv/3.1/hosp/admissions.csv.gz",
    "mimiciv/3.1/hosp/microbiologyevents.csv.gz",
    "mimiciv/3.1/hosp/d_labitems.csv.gz",
    "mimiciv/3.1/hosp/labevents.csv.gz",          # largest file, about 2.5 GB
    "mimiciv/3.1/hosp/prescriptions.csv.gz",
    "mimiciv/3.1/hosp/emar.csv.gz",
    "mimiciv/3.1/hosp/diagnoses_icd.csv.gz",
    # MIMIC-IV v3.1 icu
    "mimiciv/3.1/icu/icustays.csv.gz",
    "mimiciv/3.1/icu/inputevents.csv.gz",
    "mimiciv/3.1/icu/procedureevents.csv.gz",
]


def main():
    user = input("PhysioNet username: ").strip()
    pw = getpass.getpass("PhysioNet password (not shown): ")
    s = requests.Session(); s.auth = (user, pw); s.headers["User-Agent"] = "Wget/1.21"; refused = []
    for rel in FILES:
        sub = "ecg" if rel.startswith("mimic-iv-ecg") else "ed" if rel.startswith("mimic-iv-ed") else rel.split("/")[2]  # hosp or icu
        out = os.path.join(DEST, sub, os.path.basename(rel))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        url = f"{BASE}/{rel}"
        head = s.head(url, allow_redirects=True, timeout=60)
        if head.status_code in (401, 403):
            print(f"REFUSED {rel} ({head.status_code})"); refused.append(rel.split("/")[0]); continue
        size = int(head.headers.get("Content-Length", 0))
        have = os.path.getsize(out) if os.path.exists(out) else 0
        if size and have == size:
            print(f"ok    {rel}"); continue
        hdr = {"Range": f"bytes={have}-"} if have else {}
        print(f"get   {rel} ({size / 1e6:,.0f} MB)" + (f", resuming at {have / 1e6:,.0f} MB" if have else ""))
        with s.get(url, headers=hdr, stream=True, timeout=120) as r:
            r.raise_for_status()
            mode = "ab" if have and r.status_code == 206 else "wb"
            done = have if mode == "ab" else 0
            with open(out, mode) as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk); done += len(chunk)
                    if size: print(f"\r      {100 * done / size:5.1f}%", end="")
        print()
    if refused:
        print("\nAccess refused for:", ", ".join(sorted(set(refused))))
        print("Sign the data use agreement on each project page (physionet.org/content/<project>/), then run this script again.")
    else:
        print("All files present in", os.path.abspath(DEST))


if __name__ == "__main__":
    main()
