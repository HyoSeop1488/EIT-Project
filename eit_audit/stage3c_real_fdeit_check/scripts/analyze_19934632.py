"""Step 2: Real 10-100 kHz dispersion, empirical SNR, linearity & LORO checks on Zenodo 19934632.

Strictly read-only on extracted CSVs inside `lit_cache/extracted/19934632/`.
Key verified schema facts:
- 1040 rows per file: 10 frequencies (10..100 kHz, 10 kHz step) x 104 unordered non-adjacent pairs.
- Columns: Medicion, Par de Medicion, Voltaje de exitacion, Frecuencia, Magnitud, Fase, Conductividad.
- Magnitud is integer-valued (likely |Z| in Ohm, since Conductividad == 1/Magnitud to 5e-10).
- Fase is INTEGER DEGREES (quantization floor ±0.5°!).
- `reference_material` CSVs are byte-identical across Beef/Chicken/Pig folders (N=1 per voltage!).
- Beef/Chicken/Pork each have N=4 runs x 4 excitation voltages (200 mV, 400 mV, 1 V, 2 V).
- EIE folder has 41-freq (1 Hz - 10 kHz) 2-electrode impedance spectroscopy (beef_vs_drug run01==run02).
- NOTE: 104 pairs (1<=i<j<=16, j-i>=2, incl. 1--16, excl. 14--16) != standard 4-wire 208 adj_d1 or 96 opp_unique_d8.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BASE = Path("eit_audit/stage3c_real_fdeit_check/lit_cache/extracted/19934632")
OUT_SNR_CSV = Path("eit_audit/stage3c_real_fdeit_check/results/19934632_snr_linearity.csv")
OUT_DISP_CSV = Path("eit_audit/stage3c_real_fdeit_check/results/19934632_dispersion.csv")
OUT_JSON = Path("eit_audit/stage3c_real_fdeit_check/results/19934632_details.json")

VOLTAGES = [("200mv", 0.2), ("400mv", 0.4), ("1v", 1.0), ("2v", 2.0)]
FREQS = [10000 * k for k in range(1, 11)]  # 10..100 kHz


def load_eit_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Return complex Z (10, 104), mag (10, 104), phase_deg (10, 104), pair_labels (104,)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1040, f"{path}: expected 1040 rows, got {len(rows)}"
    mag = np.zeros((10, 104), dtype=np.float64)
    ph = np.zeros((10, 104), dtype=np.float64)
    pairs: List[str] = []
    for fi, freq in enumerate(FREQS):
        sub = [r for r in rows if int(r["Frecuencia"]) == freq]
        assert len(sub) == 104, f"{path} freq {freq}: {len(sub)}"
        if fi == 0:
            pairs = [r["Par de Medicion"] for r in sub]
        mag[fi] = [float(r["Magnitud"]) for r in sub]
        ph[fi] = [float(r["Fase"]) for r in sub]
    z = mag * np.exp(1j * np.deg2rad(ph))
    return z, mag, ph, pairs


def dr_db(v: np.ndarray) -> float:
    return float(20.0 * np.log10(np.max(np.abs(v)) / np.min(np.abs(v))))


def calibrate_ci_complex_1d(
    v1: np.ndarray, v2: np.ndarray, r1: np.ndarray, r2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    c_i = r2 / r1
    diff = v2 - c_i * v1
    return diff, diff / np.linalg.norm(r2)


def fd_weighted_complex_1d(v1: np.ndarray, v2: np.ndarray) -> Tuple[np.ndarray, complex]:
    alpha_c = complex(np.vdot(v1, v2) / np.vdot(v1, v1))
    diff = v2 - alpha_c * v1
    return diff, alpha_c


def main() -> None:
    root = BASE / "Tissues_measurements"
    # Load unique reference_material (identical MD5 verified across all 3 folders)
    ref_data: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for vtag, _ in VOLTAGES:
        p = root / "Beef Tissue" / f"eit_raw_beef_1khz_100khz_reference_material_{vtag}.csv"
        z, m, ph, _ = load_eit_csv(p)
        ref_data[vtag] = (z, m, ph)

    # Load 3 tissues x 4 voltages x 4 runs
    tissue_dirs = {
        "beef": ("Beef Tissue", "beef"),
        "chicken": ("Chicken Tissue", "chicken"),
        "pork": ("Pig_Tissue", "pork"),
    }
    data: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    pairs_ref: List[str] = []
    for mat, (folder, prefix) in tissue_dirs.items():
        for vtag, _ in VOLTAGES:
            zs, ms, phs = [], [], []
            for r in range(1, 5):
                p = root / folder / f"eit_raw_{prefix}_1khz_100khz_{vtag}_run0{r}.csv"
                z, m, ph, pairs = load_eit_csv(p)
                if not pairs_ref:
                    pairs_ref = pairs
                zs.append(z)
                ms.append(m)
                phs.append(ph)
            data[(mat, vtag)] = {
                "z": np.stack(zs, axis=0),   # (4, 10, 104)
                "mag": np.stack(ms, axis=0),
                "ph": np.stack(phs, axis=0),
            }

    # --- 1. Empirical Repeat Noise, SNR, Linearity & Inter-channel Correlation ---
    snr_rows = []
    corr_stats = {}
    # Pool centered magnitude residuals across all 3x4x4 = 48 runs for correlation check at 10k & 100k
    pooled_res_10k = []
    pooled_res_100k = []
    pooled_res_z100k = []
    for mat in ["beef", "chicken", "pork"]:
        for vtag, vval in VOLTAGES:
            z = data[(mat, vtag)]["z"]
            mag = data[(mat, vtag)]["mag"]
            ph = data[(mat, vtag)]["ph"]
            for fi, freq in [(0, 10000), (9, 100000)]:
                mf = mag[:, fi, :]  # (4, 104)
                zf = z[:, fi, :]    # (4, 104)
                pf = ph[:, fi, :]
                m_mean = mf.mean(axis=0, keepdims=True)
                z_mean = zf.mean(axis=0, keepdims=True)
                res_m = mf - m_mean
                res_z = zf - z_mean
                if fi == 0:
                    pooled_res_10k.append(res_m)
                else:
                    pooled_res_100k.append(res_m)
                    pooled_res_z100k.append(np.abs(res_z))

                # Unbiased run-to-run SD across N=4 runs per channel
                sd_ch = mf.std(axis=0, ddof=1)
                cv_ch_pct = 100.0 * sd_ch / np.maximum(m_mean[0], 1e-12)
                # Empirical single-run vector SNR (complex and magnitude-only)
                rel_errs_z = np.linalg.norm(res_z, axis=1) / np.linalg.norm(z_mean[0])
                rel_errs_m = np.linalg.norm(res_m, axis=1) / np.linalg.norm(m_mean[0])
                # Note: dividing by mean of N=4 underestimates single-run noise by sqrt(3/4);
                # apply Bessel correction factor sqrt(4/3) for unbiased single-run RMS noise!
                bessel = np.sqrt(4.0 / 3.0)
                rms_rel_z = float(np.sqrt(np.mean(rel_errs_z**2)) * bessel)
                rms_rel_m = float(np.sqrt(np.mean(rel_errs_m**2)) * bessel)
                snr_z_db = float(-20.0 * np.log10(max(rms_rel_z, 1e-12)))
                snr_m_db = float(-20.0 * np.log10(max(rms_rel_m, 1e-12)))
                # First-run vs runs 2-4 check (many DAQs have settle drift on run01!)
                r1_err = float(np.linalg.norm(mf[0] - mf[1:].mean(axis=0)) / np.linalg.norm(mf[1:].mean(axis=0)))
                r24_res = mf[1:] - mf[1:].mean(axis=0, keepdims=True)
                r24_rms = float(np.sqrt(np.mean((np.linalg.norm(r24_res, axis=1) / np.linalg.norm(mf[1:].mean(axis=0)))**2)) * np.sqrt(3.0 / 2.0))
                snr_r24_db = float(-20.0 * np.log10(max(r24_rms, 1e-12)))

                # Complex runs 2-4: raw, alpha-aligned, and linear-detrended (plus mag-only detrended)
                z24 = zf[1:]  # (3, 104)
                z24_m = z24.mean(axis=0)
                r24_z_rms = float(np.sqrt(np.mean((np.linalg.norm(z24 - z24_m, axis=1) / np.linalg.norm(z24_m))**2)) * np.sqrt(3.0 / 2.0))
                snr_z24_db = float(-20.0 * np.log10(max(r24_z_rms, 1e-12)))
                alphas = np.array([np.vdot(z24_m, z24[i]) / np.vdot(z24_m, z24_m) for i in range(3)])
                z24_al = z24 / alphas[:, None]
                r24_al_rms = float(np.sqrt(np.mean((np.linalg.norm(z24_al - z24_m, axis=1) / np.linalg.norm(z24_m))**2)) * np.sqrt(3.0 / 2.0))
                snr_al24_db = float(-20.0 * np.log10(max(r24_al_rms, 1e-12)))
                # Linear detrend: resid = run3 - 0.5*(run2 + run4); Var = 1.5 * sigma^2 under white noise
                resid_z = z24[1] - 0.5 * (z24[0] + z24[2])
                det_z_rms = float((np.linalg.norm(resid_z) / np.linalg.norm(z24_m)) / np.sqrt(1.5))
                snr_det_z24_db = float(-20.0 * np.log10(max(det_z_rms, 1e-12)))
                resid_m = mf[2] - 0.5 * (mf[1] + mf[3])
                det_m_rms = float((np.linalg.norm(resid_m) / np.linalg.norm(mf[1:].mean(axis=0))) / np.sqrt(1.5))
                snr_det_m24_db = float(-20.0 * np.log10(max(det_m_rms, 1e-12)))
                drift_r2_r4_pct = float(100.0 * (np.median(mf[3] / np.maximum(mf[1], 1e-12)) - 1.0))

                # Phase SD (degrees) — compare to integer rounding noise 1/sqrt(12) = 0.289°
                ph_sd_med = float(np.median(pf.std(axis=0, ddof=1)))
                # Flatness / kurtosis / skew of magnitude residuals (416 samples)
                flat = res_m.ravel()
                sk = float(skew(flat)) if flat.std() > 0 else 0.0
                ku = float(kurtosis(flat)) if flat.std() > 0 else 0.0
                med_mag = float(np.median(m_mean[0]))
                mag_over_v = med_mag / vval
                snr_rows.append({
                    "material": mat,
                    "voltage": vtag,
                    "v_exc": vval,
                    "freq_hz": freq,
                    "median_mag": round(med_mag, 2),
                    "mag_div_vexc": round(mag_over_v, 2),
                    "median_phase_deg": round(float(np.median(pf.mean(axis=0))), 2),
                    "adc_dr_dB": round(dr_db(m_mean[0]), 2),
                    "ch_cv_median_pct": round(float(np.median(cv_ch_pct)), 3),
                    "ch_cv_max_pct": round(float(np.max(cv_ch_pct)), 3),
                    "phase_sd_med_deg": round(ph_sd_med, 3),
                    "snr_complex_run1_4_dB": round(snr_z_db, 2),
                    "snr_mag_run1_4_dB": round(snr_m_db, 2),
                    "run01_vs_2_4_rel_pct": round(100.0 * r1_err, 3),
                    "drift_r2_r4_pct": round(drift_r2_r4_pct, 2),
                    "snr_mag_run2_4_dB": round(snr_r24_db, 2),
                    "snr_complex_run2_4_dB": round(snr_z24_db, 2),
                    "snr_alpha_al_run2_4_dB": round(snr_al24_db, 2),
                    "snr_detrend_z_run2_4_dB": round(snr_det_z24_db, 2),
                    "snr_detrend_m_run2_4_dB": round(snr_det_m24_db, 2),
                    "res_skew": round(sk, 2),
                    "res_excess_kurt": round(ku, 2),
                })

    # Reference material DR & linearity rows
    ref_summary = []
    for vtag, vval in VOLTAGES:
        z, m, ph = ref_data[vtag]
        for fi, freq in [(0, 10000), (9, 100000)]:
            ref_summary.append({
                "voltage": vtag, "v_exc": vval, "freq_hz": freq,
                "median_mag": float(np.median(m[fi])),
                "mag_div_vexc": float(np.median(m[fi]) / vval),
                "median_phase_deg": float(np.median(ph[fi])),
                "adc_dr_dB": dr_db(m[fi]),
            })

    # Inter-channel residual correlation (runs 1..4 vs runs 2..4!)
    def offdiag_corr_metrics(blocks: List[np.ndarray]) -> Dict[str, float]:
        X = np.vstack(blocks)  # (48, 104)
        # Drop constant channels
        std = X.std(axis=0)
        keep = std > 1e-12
        C = np.corrcoef(X[:, keep], rowvar=False)
        iu = np.triu_indices(C.shape[0], k=1)
        vals = C[iu]
        # Effective correlation: mean |r|, 95th pct |r|, mean signed r (common-mode drift!)
        return {
            "n_runs": int(X.shape[0]),
            "n_active_ch": int(keep.sum()),
            "mean_signed_r": float(np.mean(vals)),
            "mean_abs_r": float(np.mean(np.abs(vals))),
            "p95_abs_r": float(np.percentile(np.abs(vals), 95)),
            "white_noise_expected_mean_abs_r": float(np.sqrt(2.0 / (np.pi * (X.shape[0] - 1)))),
        }

    # Same excluding run01 (drift check!)
    r24_10k = [b[1:] - b[1:].mean(axis=0, keepdims=True) for b in [data[(m, v)]["mag"][:, 0, :] for m in ["beef", "chicken", "pork"] for v, _ in VOLTAGES]]
    r24_100k = [b[1:] - b[1:].mean(axis=0, keepdims=True) for b in [data[(m, v)]["mag"][:, 9, :] for m in ["beef", "chicken", "pork"] for v, _ in VOLTAGES]]
    corr_stats = {
        "mag_10k_all4": offdiag_corr_metrics(pooled_res_10k),
        "mag_100k_all4": offdiag_corr_metrics(pooled_res_100k),
        "mag_10k_runs2_4": offdiag_corr_metrics(r24_10k),
        "mag_100k_runs2_4": offdiag_corr_metrics(r24_100k),
    }

    # --- 2. 10 -> 100 kHz Dispersion & fdEIT Calibration (Raw, fdW, fdC, LOVO, LORO) ---
    disp_rows = []
    # Also store 104-dim normalized fdC vectors per sample for classification check
    clf_X_fdC = []
    clf_X_fdW = []
    clf_y = []
    clf_run = []
    clf_v = []

    for mat in ["beef", "chicken", "pork"]:
        for vtag, vval in VOLTAGES:
            z = data[(mat, vtag)]["z"]
            m = data[(mat, vtag)]["mag"]
            ph = data[(mat, vtag)]["ph"]
            r_z, r_m, r_ph = ref_data[vtag]
            r1, r2 = r_z[0], r_z[9]

            # Raw frequency ratio (100k/10k) and phase jump (100k - 10k)
            ratio_med = float(np.median(m[:, 9, :].mean(axis=0) / m[:, 0, :].mean(axis=0)))
            dph_med = float(np.median(ph[:, 9, :].mean(axis=0) - ph[:, 0, :].mean(axis=0)))

            # Per-run fdW & fdC (complex and magnitude-only)
            fdw_pcts, fdc_pcts, fdc_mag_pcts, fdc_phases = [], [], [], []
            for ri in range(4):
                v1, v2 = z[ri, 0], z[ri, 9]
                d_fdw, _ = fd_weighted_complex_1d(v1, v2)
                fdw_pcts.append(float(100.0 * np.linalg.norm(d_fdw) / np.linalg.norm(v2)))
                d_fdc, d_fdc_norm = calibrate_ci_complex_1d(v1, v2, r1, r2)
                fdc_pcts.append(float(100.0 * np.linalg.norm(d_fdc_norm)))
                # Real mag-only c_i
                dm_fdc = m[ri, 9] - (r_m[9] / r_m[0]) * m[ri, 0]
                fdc_mag_pcts.append(float(100.0 * np.linalg.norm(dm_fdc) / np.linalg.norm(r_m[9])))
                # Mean phase difference between calibrated fdC and ref 100kHz vector
                ang = float(np.rad2deg(np.angle(np.vdot(r2, d_fdc))))
                fdc_phases.append(ang)

                clf_X_fdC.append(np.concatenate([d_fdc_norm.real, d_fdc_norm.imag]))
                dw_norm = d_fdw / np.linalg.norm(v2)
                clf_X_fdW.append(np.concatenate([dw_norm.real, dw_norm.imag]))
                clf_y.append(mat)
                clf_run.append(ri)
                clf_v.append(vtag)

            # Cross-voltage (LOVO) c_i transfer: apply 1V c_i to other voltages, and 400mV c_i to 200mV/2V
            c_i_1v = ref_data["1v"][0][9] / ref_data["1v"][0][0]
            c_i_400 = ref_data["400mv"][0][9] / ref_data["400mv"][0][0]
            x_1v_pcts = [
                float(100.0 * np.linalg.norm(z[ri, 9] - c_i_1v * z[ri, 0]) / np.linalg.norm(ref_data["1v"][0][9]))
                for ri in range(4)
            ]
            x_400_pcts = [
                float(100.0 * np.linalg.norm(z[ri, 9] - c_i_400 * z[ri, 0]) / np.linalg.norm(ref_data["400mv"][0][9]))
                for ri in range(4)
            ]
            # Empty-ref cross-voltage residual (apply 1V c_i to this voltage's reference_material!)
            ref_x1v_err = float(100.0 * np.linalg.norm(r2 - c_i_1v * r1) / np.linalg.norm(r2))
            disp_rows.append({
                "material": mat,
                "voltage": vtag,
                "v_exc": vval,
                "ratio_100k_10k_med": round(ratio_med, 4),
                "dphase_100k_10k_deg": round(dph_med, 2),
                "fdW_complex_mean_pct": round(float(np.mean(fdw_pcts)), 3),
                "fdC_complex_mean_pct": round(float(np.mean(fdc_pcts)), 3),
                "fdC_mag_mean_pct": round(float(np.mean(fdc_mag_pcts)), 3),
                "fdC_phase_vs_r2_deg": round(float(np.mean(fdc_phases)), 2),
                "fdC_transfer_from_1v_pct": round(float(np.mean(x_1v_pcts)), 3),
                "fdC_transfer_from_400mv_pct": round(float(np.mean(x_400_pcts)), 3),
                "ref_transfer_from_1v_err_pct": round(ref_x1v_err, 3),
                "sar_vs_ref_1v_transfer": round(float(np.mean(x_1v_pcts)) / max(ref_x1v_err, 1e-6), 3) if vtag != "1v" else None,
            })

    # Reference material cross-voltage matrix (100k/10k c_i error!)
    ref_xvolt_err = {}
    for vs, _ in VOLTAGES:
        rs1, rs2 = ref_data[vs][0][0], ref_data[vs][0][9]
        cs = rs2 / rs1
        for vt, _ in VOLTAGES:
            if vs == vt:
                continue
            rt1, rt2 = ref_data[vt][0][0], ref_data[vt][0][9]
            err = float(100.0 * np.linalg.norm(rt2 - cs * rt1) / np.linalg.norm(rt2))
            ref_xvolt_err[f"{vs}->{vt}"] = round(err, 3)

    # Full 10-freq normalized curves (median across 104 pairs, mean across 4 runs)
    curves_10_100k = {}
    for vtag in ["200mv", "400mv", "1v", "2v"]:
        curves_10_100k[vtag] = {
            "ref_mag": [float(np.median(ref_data[vtag][1][fi])) for fi in range(10)],
            "ref_ph": [float(np.median(ref_data[vtag][2][fi])) for fi in range(10)],
        }
        for mat in ["beef", "chicken", "pork"]:
            curves_10_100k[vtag][f"{mat}_mag"] = [float(np.median(data[(mat, vtag)]["mag"][:, fi, :].mean(axis=0))) for fi in range(10)]
            curves_10_100k[vtag][f"{mat}_ph"] = [float(np.median(data[(mat, vtag)]["ph"][:, fi, :].mean(axis=0))) for fi in range(10)]

    # --- 3. 3-Tissue Classification Sanity Check (Strict LORO + LOVO!) ---
    X_fdC = np.array(clf_X_fdC)  # (48, 208) = 3 mats x 4 voltages x 4 runs
    X_fdW = np.array(clf_X_fdW)
    y = np.array(clf_y)
    runs = np.array(clf_run)
    volts = np.array(clf_v)

    def eval_clf(X: np.ndarray, y_sub: np.ndarray, groups: np.ndarray, kind: str = "logreg") -> Dict[str, float]:
        tr_accs, va_accs = [], []
        for g in np.unique(groups):
            va_mask = groups == g
            tr_mask = ~va_mask
            Xtr, ytr = X[tr_mask], y_sub[tr_mask]
            Xva, yva = X[va_mask], y_sub[va_mask]
            if kind == "logreg":
                sc = StandardScaler().fit(Xtr)
                clf = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
                clf.fit(sc.transform(Xtr), ytr)
                tr_accs.append(float((clf.predict(sc.transform(Xtr)) == ytr).mean()))
                va_accs.append(float((clf.predict(sc.transform(Xva)) == yva).mean()))
            else:
                # Nearest-centroid cosine
                classes = np.unique(ytr)
                cents = np.stack([Xtr[ytr == c].mean(axis=0) for c in classes])
                cents = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
                def pred(Xm):
                    Xn = Xm / np.maximum(np.linalg.norm(Xm, axis=1, keepdims=True), 1e-12)
                    return classes[np.argmax(Xn @ cents.T, axis=1)]
                tr_accs.append(float((pred(Xtr) == ytr).mean()))
                va_accs.append(float((pred(Xva) == yva).mean()))
        return {"train_acc": float(np.mean(tr_accs)), "val_acc": float(np.mean(va_accs)), "n_folds": int(len(np.unique(groups)))}

    m24 = runs >= 1  # settled runs 2-4 (N=36)
    clf_results = {
        "n_samples_all4": int(len(y)),
        "n_samples_runs2_4": int(m24.sum()),
        "note": "Tiny N=48 (all4) / N=36 (runs2-4); static meat pieces (3 samples total), so LORO/LOVO reflect sample-specific spatial+spectral signatures, NOT multi-subject generalization!",
        "fdC_LORO_logreg": eval_clf(X_fdC, y, runs, "logreg"),
        "fdC_LORO_centroid": eval_clf(X_fdC, y, runs, "centroid"),
        "fdC_LOVO_logreg": eval_clf(X_fdC, y, volts, "logreg"),
        "fdC_LOVO_centroid": eval_clf(X_fdC, y, volts, "centroid"),
        "fdW_LOVO_logreg": eval_clf(X_fdW, y, volts, "logreg"),
        "fdW_LOVO_centroid": eval_clf(X_fdW, y, volts, "centroid"),
        "fdC_runs24_LOVO_centroid": eval_clf(X_fdC[m24], y[m24], volts[m24], "centroid"),
        "fdW_runs24_LOVO_centroid": eval_clf(X_fdW[m24], y[m24], volts[m24], "centroid"),
        "fdW_runs24_LORO_centroid": eval_clf(X_fdW[m24], y[m24], runs[m24], "centroid"),
    }

    # --- 4. Quick EIE 1 Hz - 10 kHz summary (read-only) ---
    eie_summary = {}
    for p in sorted((BASE / "Tissues_measurements_EIE").glob("*.csv")):
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        rows_e = list(csv.DictReader(lines[1:]))
        # Row 0 is 10 kHz, last row is ~1 Hz
        f_hi = float(rows_e[0]["freq / Hz"])
        z_hi = float(rows_e[0]["Z / Ohm"])
        ph_hi = float(rows_e[0][list(rows_e[0].keys())[1]])
        f_lo = float(rows_e[-1]["freq / Hz"])
        z_lo = float(rows_e[-1]["Z / Ohm"])
        eie_summary[p.name] = {
            "n_freqs": len(rows_e), "f_hi_hz": f_hi, "Z_hi_ohm": z_hi, "neg_phase_hi_deg": ph_hi,
            "f_lo_hz": f_lo, "Z_lo_ohm": z_lo,
        }

    # Write CSVs & JSON
    OUT_SNR_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_SNR_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(snr_rows[0].keys()))
        w.writeheader()
        w.writerows(snr_rows)

    with open(OUT_DISP_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(disp_rows[0].keys()))
        w.writeheader()
        w.writerows(disp_rows)

    payload = {
        "record_id": "19934632",
        "doi": "10.5281/zenodo.19934632",
        "license": "cc-by-4.0",
        "schema_flags": {
            "modality": "COMPLEX_INTEGER_QUANTIZED (Magnitud int, Fase int deg; Conductividad == 1/Magnitud)",
            "pair_order": "EXPLICIT_104_PAIRS_1_TO_16_NONADJ_INCL_1_16_EXCL_14_16 (NOT standard 4-wire adj_d1=208 or opp_unique_d8=96)",
            "ref_material_replicates": "N=1 per voltage (MD5 byte-identical across Beef/Chicken/Pig folders)",
            "eie_duplicate_note": "eie_beef_vs_drug_measurement__1khz_10khz_run_01.csv == run_02.csv (MD5 13bd55ea)",
            "n_tissue_runs": 4,
            "n_voltages": 4,
            "n_freqs": 10,
            "freqs_hz": FREQS,
            "phase_quantization_deg": 1.0,
            "phase_quant_ceiling_dB": round(float(-20.0 * np.log10(np.deg2rad(1.0 / np.sqrt(12.0)))), 2),
        },
        "ref_summary": ref_summary,
        "snr_linearity_rows": snr_rows,
        "residual_correlation": corr_stats,
        "dispersion_rows": disp_rows,
        "ref_cross_voltage_ci_err_pct": ref_xvolt_err,
        "curves_10_100k": curves_10_100k,
        "classification_sanity": clf_results,
        "eie_1hz_10khz_summary": eie_summary,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save raw pooled correlation matrix for plotting (small 104x104 summary inside results?)
    # Keep JSON lean: save compact arrays in script during plotting directly from raw files.

    # Stdout summary
    print("=== 19934632 ANALYSIS SUMMARY ===")
    print("Reference material (N=1/voltage):")
    for r in ref_summary:
        print(f"  {r['voltage']:5s} {r['freq_hz']:6d} Hz: med|Z|={r['median_mag']:7.1f}, |Z|/V={r['mag_div_vexc']:7.1f}, ph={r['median_phase_deg']:5.1f} deg, DR={r['adc_dr_dB']:.2f} dB")
    print("\nEmpirical SNR & run01 drift (beef/chicken/pork, N=4 runs/voltage):")
    for r in snr_rows:
        print(f"  {r['material']:7s} {r['voltage']:5s} {r['freq_hz']:6d} Hz: DR={r['adc_dr_dB']:5.2f} dB | CVmed={r['ch_cv_median_pct']:5.2f}% | SNRz={r['snr_complex_run1_4_dB']:5.2f} dB | SNRm={r['snr_mag_run1_4_dB']:5.2f} dB | r1vs24={r['run01_vs_2_4_rel_pct']:5.2f}% | SNR24={r['snr_mag_run2_4_dB']:5.2f} dB | phSD={r['phase_sd_med_deg']:.2f} deg")
    print("\nInter-channel residual correlation (vs ideal white noise):")
    for k, v in corr_stats.items():
        print(f"  {k:18s}: n={v['n_runs']:2d}, mean_r={v['mean_signed_r']:+.3f}, mean|r|={v['mean_abs_r']:.3f} (white={v['white_noise_expected_mean_abs_r']:.3f}), p95|r|={v['p95_abs_r']:.3f}")
    print("\n10->100 kHz Dispersion & fdC calibration:")
    for r in disp_rows:
        print(f"  {r['material']:7s} {r['voltage']:5s}: 100k/10k={r['ratio_100k_10k_med']:.3f}, dph={r['dphase_100k_10k_deg']:+5.1f} deg | fdW={r['fdW_complex_mean_pct']:5.2f}% | fdC_z={r['fdC_complex_mean_pct']:5.2f}% | fdC_m={r['fdC_mag_mean_pct']:5.2f}% | x1V={r['fdC_transfer_from_1v_pct']:5.2f}% (ref_err={r['ref_transfer_from_1v_err_pct']:5.2f}%)")
    print("\nRef cross-voltage c_i error (%):", ref_xvolt_err)
    print("\nClassification sanity (N=48):")
    for k, v in clf_results.items():
        if isinstance(v, dict):
            print(f"  {k:20s}: train={v['train_acc']*100:5.1f}%, val={v['val_acc']*100:5.1f}% ({v['n_folds']} folds)")


if __name__ == "__main__":
    main()
