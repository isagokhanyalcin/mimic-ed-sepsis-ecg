#!/usr/bin/env python3
"""
Scenario A — Local WFDB Raw QRS Amplitude & Optional Kors Spatial QRS-T Angle Analysis.

Run locally on the investigator's computer ONLY (PhysioNet DUA compliant):
    python scripts/waveform/02_wfdb_low_voltage_and_spatial.py D:/mimic work results/waveform_sample --spatial

Outputs ONLY aggregate tables (cells < 10 suppressed as "<10"):
  - A1_waveform_statement_agreement.csv (Cohen's kappa, sensitivity, specificity, PPV, NPV vs Madias criteria)
  - A2_waveform_mortality_models.csv    (bounded-MI logistic regression: statement vs measured low voltage & continuous amplitude)
  - A3_spatial_qrst_models.csv          (optional Kors-matrix spatial QRS-T angle mortality models)
"""

import argparse
import os
import sys
import warnings
import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import cohen_kappa_score, confusion_matrix

warnings.filterwarnings("ignore")

SMALL = 10
LIMB_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF")
PREC_LEADS = ("V1", "V2", "V3", "V4", "V5", "V6")

# Kors regression matrix mapping (I, II, V1..V6) -> (X, Y, Z)
KORS = np.array([
    [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],   # X
    [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],  # Y
    [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31],  # Z
], dtype=float)
KORS_LEADS = ("I", "II", "V1", "V2", "V3", "V4", "V5", "V6")


def cnt(k: int):
    return int(k) if k >= SMALL else "<10"


def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 150.0) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    b, a = butter(2, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, x, axis=0)


def _read_wfdb_native(rec_base_path: str):
    """Pure-NumPy reader for standard WFDB format-16 (.hea + .dat) ECG records (no wfdb package required)."""
    hea_path = rec_base_path + ".hea"
    dat_path = rec_base_path + ".dat"
    with open(hea_path, "r", encoding="utf-8", errors="replace") as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    hdr = lines[0].split()
    n_sig = int(hdr[1])
    fs = float(hdr[2].split("/")[0])
    n_samp = int(hdr[3]) if len(hdr) > 3 else 0
    gains, baselines, names = [], [], []
    for ln in lines[1 : 1 + n_sig]:
        parts = ln.split()
        gain_str = parts[2].split("(")[0].split("/")[0]
        gain = float(gain_str) if gain_str else 200.0
        if gain == 0:
            gain = 200.0
        base = 0.0
        if "(" in parts[2] and ")" in parts[2]:
            base = float(parts[2].split("(")[1].split(")")[0])
        elif len(parts) > 4:
            try:
                base = float(parts[4])
            except ValueError:
                base = 0.0
        gains.append(gain)
        baselines.append(base)
        names.append(parts[-1])
    raw = np.fromfile(dat_path, dtype="<i2")
    if n_samp > 0 and len(raw) >= n_samp * n_sig:
        raw = raw[: n_samp * n_sig]
    arr = raw.reshape(-1, n_sig).astype(float)
    arr[arr == -32768] = np.nan
    sig = (arr - np.array(baselines)) / np.array(gains)
    return sig, fs, names


def measure_wfdb(rec_base_path: str, compute_spatial: bool = False) -> dict:
    out = {"wfdb_ok": False}
    try:
        try:
            import wfdb
            r = wfdb.rdrecord(rec_base_path)
            sig = np.asarray(r.p_signal, dtype=float)
            fs = float(r.fs)
            names = [n.upper() for n in r.sig_name]
        except ImportError:
            sig, fs, raw_names = _read_wfdb_native(rec_base_path)
            names = [n.upper() for n in raw_names]
    except Exception:
        return out
    if sig.ndim != 2 or len(sig) < int(4 * fs):
        return out
    if np.isnan(sig).any():
        # interpolate minor NaNs column-wise
        for j in range(sig.shape[1]):
            col = sig[:, j]
            if np.isnan(col).all():
                return out
            if np.isnan(col).any():
                idx_ok = np.where(~np.isnan(col))[0]
                sig[:, j] = np.interp(np.arange(len(col)), idx_ok, col[idx_ok])

    x = bandpass(sig, fs, 0.5, 150.0)
    idx = {n: i for i, n in enumerate(names)}
    if not all(l in idx for l in LIMB_LEADS):
        return out

    # Beat detection on summed derivative
    e = np.abs(np.diff(x, axis=0)).sum(1)
    win = max(3, int(0.04 * fs))
    e = np.convolve(e, np.ones(win) / win, "same")
    pk, _ = find_peaks(e, distance=int(0.2 * fs), height=0.35 * np.percentile(e, 99))
    if len(pk) < 4:
        return out
    rr = np.diff(pk)
    mrr = np.median(rr)
    keep = np.r_[False, np.abs(rr - mrr) < 0.2 * mrr] & np.r_[np.abs(rr - mrr) < 0.2 * mrr, False]
    pk = pk[keep] if keep.sum() >= 3 else pk[1:-1]
    pre = int(min(0.25, 0.4 * mrr / fs) * fs)
    post = int(min(0.65, 0.85 * mrr / fs) * fs)
    pk = pk[(pk - pre >= 0) & (pk + post < len(x))]
    if len(pk) < 3:
        return out

    mb = np.median(np.stack([x[p - pre : p + post] for p in pk]), axis=0)
    # QRS onset / offset
    sl = np.convolve(np.abs(np.gradient(mb, axis=0)).sum(1), np.ones(5) / 5.0, "same")
    c0 = max(0, pre - int(0.06 * fs))
    c = c0 + int(np.argmax(sl[c0 : pre + int(0.06 * fs)]))
    thr = 0.10 * sl[c]
    on = c
    while on > max(1, c - int(0.12 * fs)) and sl[on] > thr:
        on -= 1
    off = c
    run = 0
    while off < min(len(sl) - 1, c + int(0.16 * fs)):
        run = run + 1 if sl[off] < thr else 0
        if run >= int(0.008 * fs):
            break
        off += 1
    off -= run
    if off - on < int(0.04 * fs):
        return out

    b0 = slice(max(0, on - int(0.02 * fs)), max(1, on))
    mbc = mb - mb[b0].mean(axis=0)
    qrs_seg = mbc[on : off + 1]

    limb_p2p = [float(qrs_seg[:, idx[l]].max() - qrs_seg[:, idx[l]].min()) for l in LIMB_LEADS]
    prec_p2p = [float(qrs_seg[:, idx[l]].max() - qrs_seg[:, idx[l]].min()) for l in PREC_LEADS if l in idx]

    max_limb = max(limb_p2p)
    mean_limb = float(np.mean(limb_p2p))
    max_prec = max(prec_p2p) if prec_p2p else np.nan

    out.update(
        wfdb_ok=True,
        max_limb_mv=max_limb,
        mean_limb_mv=mean_limb,
        max_prec_mv=max_prec,
        lv_measured_limb=int(max_limb < 0.5),
        lv_measured_prec=int(max_prec < 1.0) if np.isfinite(max_prec) else np.nan,
        lv_measured_any=int((max_limb < 0.5) or (np.isfinite(max_prec) and max_prec < 1.0)),
    )

    if compute_spatial and all(l in idx for l in KORS_LEADS):
        rms = np.sqrt((mbc ** 2).mean(axis=1))
        s0 = off + int(0.06 * fs)
        s1 = min(len(rms) - 2, off + int(0.55 * mrr))
        if s1 - s0 >= int(0.05 * fs):
            tp = s0 + int(np.argmax(rms[s0:s1]))
            d_rms = np.gradient(rms)
            k = tp + int(np.argmin(d_rms[tp : s1 + 1])) if s1 > tp else tp
            tend = int(min(max(k + (rms[k] / -d_rms[k] if d_rms[k] < 0 else 0), tp + 1), len(rms) - 1))
            mat8 = np.stack([mbc[:, idx[l]] for l in KORS_LEADS], axis=0)  # 8 x T
            xyz = KORS @ mat8  # 3 x T
            q_vec = xyz[:, on : off + 1].mean(axis=1)
            t_vec = xyz[:, off : tend + 1].mean(axis=1)
            qn, tn = np.linalg.norm(q_vec), np.linalg.norm(t_vec)
            if qn > 1e-6 and tn > 1e-6:
                cos_a = float(np.clip(np.dot(q_vec, t_vec) / (qn * tn), -1.0, 1.0))
                out["spatial_qrst"] = float(np.degrees(np.arccos(cos_a)))
    return out


def rubin_or(fits, term: str):
    b = np.array([f.params[term] for f in fits])
    v = np.array([f.bse[term] ** 2 for f in fits])
    m = len(b)
    qbar, ubar, bvar = b.mean(), v.mean(), b.var(ddof=1)
    t = ubar + (1 + 1 / m) * bvar
    df = (m - 1) * (1 + ubar / ((1 + 1 / m) * bvar)) ** 2 if bvar > 0 else 1e6
    se = np.sqrt(t)
    tc = stats.t.ppf(0.975, df)
    return (
        round(float(np.exp(qbar)), 3),
        round(float(np.exp(qbar - tc * se)), 3),
        round(float(np.exp(qbar + tc * se)), 3),
        float(2 * stats.t.sf(abs(qbar / se), df)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure WFDB QRS voltage and optional spatial QRS-T angle.")
    parser.add_argument("mimic_dir")
    parser.add_argument("work_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--spatial", action="store_true", help="Also compute Kors-matrix spatial QRS-T angle.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    d0 = pd.read_parquet(os.path.join(args.work_dir, "cohort.parquet"))
    d = d0[d0.visit_rank == 1].copy().reset_index(drop=True)
    con = duckdb.connect(os.path.join(args.work_dir, "mimic.duckdb"), read_only=True)
    ecg_map = con.execute("SELECT stay_id::BIGINT AS stay_id, study_id::BIGINT AS study_id FROM ecg1").df()
    con.close()
    d = d.merge(ecg_map, on="stay_id", how="inner")
    recs = pd.read_csv(os.path.join(args.mimic_dir, "ecg", "record_list.csv"), usecols=["study_id", "path"])
    recs["study_id"] = recs["study_id"].astype("int64")
    d = d.merge(recs, on="study_id", how="inner")

    ecg_root = os.path.join(args.mimic_dir, "ecg")
    rows = []
    for _, r in d.iterrows():
        base = os.path.join(ecg_root, str(r["path"]).replace("/", os.sep))
        if os.path.exists(base + ".hea") and os.path.exists(base + ".dat"):
            res = measure_wfdb(base, compute_spatial=args.spatial)
            res["study_id"] = r["study_id"]
            rows.append(res)

    if not rows:
        print("[ERROR] İndirilmiş WFDB dosyası bulunamadı. Önce 01_download_wfdb_waveforms.py çalıştırın.")
        return 1

    wdf = pd.DataFrame(rows)
    m = d.merge(wdf, on="study_id", how="inner")
    ok_df = m[m["wfdb_ok"]].copy()
    print(f"[INFO] {len(m)} WFDB kaydından {len(ok_df)} tanesi başarıyla ölçüldü.")

    # A1: Agreement between vendor statement and waveform-measured Madias limb-lead low voltage
    y_true = ok_df["lv_measured_limb"].astype(int).values
    y_pred = ok_df["low_volt"].astype(int).values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    kappa = cohen_kappa_score(y_true, y_pred)
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan

    pd.DataFrame([{
        "n_measured": cnt(len(ok_df)),
        "statement_pos_n": cnt(int(y_pred.sum())),
        "measured_limb_pos_n": cnt(int(y_true.sum())),
        "tp": cnt(int(tp)),
        "fp": cnt(int(fp)),
        "fn": cnt(int(fn)),
        "tn": cnt(int(tn)),
        "cohen_kappa": round(float(kappa), 3),
        "sensitivity": round(float(sens), 3),
        "specificity": round(float(spec), 3),
        "ppv": round(float(ppv), 3),
        "npv": round(float(npv), 3),
    }]).to_csv(os.path.join(args.out_dir, "A1_waveform_statement_agreement.csv"), index=False)
    print("[OK] A1_waveform_statement_agreement.csv yazıldı.")

    # A2: Mortality models (bounded MI on measured subset)
    for c in ok_df.columns:
        if str(ok_df[c].dtype) in ("boolean", "bool"):
            ok_df[c] = ok_df[c].fillna(False).astype(int)
    ok_df["female"] = ok_df["female"].astype(int)
    ok_df["death30"] = ok_df["death30"].astype(int)
    ok_df["age10"] = ok_df["age"] / 10.0
    ok_df["hr10"] = ok_df["hr"] / 10.0
    ok_df["sbp10"] = ok_df["sbp"] / 10.0
    ok_df["qrsd10"] = ok_df["qrsd"] / 10.0
    ok_df["temp_c"] = (ok_df["temp"] - 32.0) * 5.0 / 9.0
    ok_df["mean_limb_02mv"] = -ok_df["mean_limb_mv"] / 0.2  # OR per 0.2 mV decrease

    cov = [c for c in ["age10", "female", "hr10", "rr_tri", "sbp10", "temp_c", "spo2",
                       "acuity", "lactate_6h", "creat_6h", "cci", "qrsd10", "afib"]
           if c in ok_df.columns and ok_df[c].nunique(dropna=True) > 1]
    range_c = {"hr10": (2.0, 25.0), "rr_tri": (4.0, 60.0), "sbp10": (4.0, 26.0), "temp_c": (30.0, 43.0),
               "spo2": (50.0, 100.0), "acuity": (1.0, 5.0), "lactate_6h": (0.3, 30.0), "creat_6h": (0.1, 20.0), "qrsd10": (4.0, 25.0)}
    imp_cols = cov + ["low_volt", "lv_measured_limb", "mean_limb_02mv", "death30"]
    lo = [range_c.get(c, (-np.inf, np.inf))[0] for c in imp_cols]
    hi = [range_c.get(c, (-np.inf, np.inf))[1] for c in imp_cols]

    imps = []
    for i in range(20):
        imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=200 + i, min_value=lo, max_value=hi)
        z = ok_df.copy()
        z[imp_cols] = imp.fit_transform(ok_df[imp_cols])
        z["death30"] = (z["death30"] >= 0.5).astype(int)
        imps.append(z)

    a2_rows = []
    for expo, label in [
        ("low_volt", "Automated limb-lead low-voltage statement"),
        ("lv_measured_limb", "Waveform-measured limb-lead low voltage (<0.5 mV)"),
        ("mean_limb_02mv", "Mean limb-lead QRS amplitude (per 0.2 mV decrease)"),
    ]:
        form = f"death30 ~ {expo} + " + " + ".join(cov)
        fits = [smf.logit(form, z).fit(disp=0) for z in imps]
        o, l_, h_, p_ = rubin_or(fits, expo)
        a2_rows.append({"exposure": label, "n": cnt(len(ok_df)), "deaths30": cnt(int(ok_df.death30.sum())), "OR": o, "CI_lo": l_, "CI_hi": h_, "p": p_})
    pd.DataFrame(a2_rows).to_csv(os.path.join(args.out_dir, "A2_waveform_mortality_models.csv"), index=False)
    print("[OK] A2_waveform_mortality_models.csv yazıldı.")

    # A3: Spatial QRS-T angle (optional)
    if args.spatial and "spatial_qrst" in ok_df.columns and ok_df["spatial_qrst"].notna().sum() >= 50:
        sp = ok_df.dropna(subset=["spatial_qrst"]).copy()
        sp["sp10"] = sp["spatial_qrst"] / 10.0
        sp_imp_cols = cov + ["sp10", "death30"]
        lo_s = [range_c.get(c, (-np.inf, np.inf))[0] for c in sp_imp_cols]
        hi_s = [range_c.get(c, (-np.inf, np.inf))[1] for c in sp_imp_cols]
        sp_imps = []
        for i in range(20):
            imp = IterativeImputer(max_iter=10, sample_posterior=True, random_state=300 + i, min_value=lo_s, max_value=hi_s)
            z = sp.copy()
            z[sp_imp_cols] = imp.fit_transform(sp[sp_imp_cols])
            z["death30"] = (z["death30"] >= 0.5).astype(int)
            sp_imps.append(z)
        fits_sp = [smf.logit("death30 ~ sp10 + " + " + ".join(cov), z).fit(disp=0) for z in sp_imps]
        o, l_, h_, p_ = rubin_or(fits_sp, "sp10")
        pd.DataFrame([{
            "exposure": "Kors spatial QRS-T angle (per 10°)",
            "n": cnt(len(sp)),
            "deaths30": cnt(int(sp.death30.sum())),
            "median_deg": round(float(sp.spatial_qrst.median()), 1),
            "OR": o,
            "CI_lo": l_,
            "CI_hi": h_,
            "p": p_,
        }]).to_csv(os.path.join(args.out_dir, "A3_spatial_qrst_models.csv"), index=False)
        print("[OK] A3_spatial_qrst_models.csv yazıldı.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
