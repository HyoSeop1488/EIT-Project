"""Step 1: Real tdEIT vs fdEIT contrast, baseline floor & cross-level check on Zenodo 18407993.

Strictly read-only on extracted CSVs inside `lit_cache/extracted/18407993/`.
Key verified schema facts:
- 104 rows per file, NO header, comma-separated, dot decimals.
- MAGNITUDE_ONLY: col0 is primary magnitude (units UNVERIFIED, likely |Z| or |V|); col1 is a
  1/1024-quantized secondary channel strongly anti-correlated with col0 (r ≈ -0.94), NOT phase.
- SinHeader_DT_L1/Med_1M_CALI.csv is a corrupted 3-column sheet (col0 ≈ Vacio, col1 == E1,
  col2 == log10(col1/col0)). We still report raw checks using col0 while explicitly flagging it.
- Read_Me2.txt names the second inclusion E16, while CSV filenames use E1.
- Frequencies available: DF has 10k (CALI & Med) + 50k, 500k, 1M (NO 100 kHz!); DT has 50k, 500k, 1M.
- Pair ordering is UNVERIFIED in CSVs/TXT (PAIR_ORDER_UNVERIFIED); all metrics are computed
  natively in 104-vector space (no 16x13 reshape or F2_hankel_svd).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

BASE = Path("eit_audit/stage3c_real_fdeit_check/lit_cache/extracted/18407993")
OUT_CSV = Path("eit_audit/stage3c_real_fdeit_check/results/18407993_summary.csv")
OUT_JSON = Path("eit_audit/stage3c_real_fdeit_check/results/18407993_details.json")


def load_col0(rel_path: str) -> np.ndarray:
    arr = np.loadtxt(BASE / rel_path, delimiter=",")
    assert arr.shape[0] == 104, f"Unexpected rows in {rel_path}: {arr.shape}"
    return np.asarray(arr[:, 0], dtype=np.float64)


def dr_db(v: np.ndarray) -> float:
    return float(20.0 * np.log10(np.max(np.abs(v)) / np.min(np.abs(v))))


def rel_l2_pct(a: np.ndarray, b: np.ndarray) -> float:
    return float(100.0 * np.linalg.norm(a - b) / np.linalg.norm(b))


def snr_db_from_pct(pct: float) -> float:
    return float(-20.0 * np.log10(max(pct / 100.0, 1e-15)))


def fd_weighted_pct(v_f1: np.ndarray, v_f2: np.ndarray) -> Tuple[np.ndarray, float]:
    """Scale-aligned real weighted fdEIT residual: v_f2 - alpha * v_f1 (alpha = <v2,v1>/<v1,v1>)."""
    alpha = float(np.dot(v_f2, v_f1) / np.dot(v_f1, v_f1))
    diff = v_f2 - alpha * v_f1
    pct = float(100.0 * np.linalg.norm(diff) / np.linalg.norm(v_f2))
    return diff, pct


def fd_calibrated_pct(
    v_f1: np.ndarray, v_f2: np.ndarray, r_f1: np.ndarray, r_f2: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Per-channel real ratio calibrated fdEIT: v_f2 - (r_f2 / r_f1) * v_f1."""
    c_i = r_f2 / r_f1
    diff = v_f2 - c_i * v_f1
    pct = float(100.0 * np.linalg.norm(diff) / np.linalg.norm(r_f2))
    return diff, pct


def td_pct(v_target: np.ndarray, v_ref: np.ndarray) -> Tuple[np.ndarray, float]:
    diff = v_target - v_ref
    return diff, float(100.0 * np.linalg.norm(diff) / np.linalg.norm(v_ref))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    # Check col0 vs col1 properties across ALL 47 files
    all_csvs = sorted(list(BASE.rglob("*.csv")) + list(BASE.rglob("*.CSV")))
    corrs = []
    max_q_err = []
    flagged_files = []
    for p in all_csvs:
        arr = np.loadtxt(p, delimiter=",")
        if arr.shape != (104, 2):
            flagged_files.append(f"{p.relative_to(BASE)}: shape={arr.shape}")
            continue
        corrs.append(float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]))
        max_q_err.append(float(np.max(np.abs(arr[:, 1] * 1024.0 - np.round(arr[:, 1] * 1024.0)))))

    # Load DT (time-difference) dataset: L0 and L1
    dt_files = {
        ("L0", "50k"): {
            "CALI": "SinHeader_DT_L0/Med_50K_CALI.csv",
            "Vacio": "SinHeader_DT_L0/Med_50K_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L0/Med_50K_Carne_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L0/Med_50K_Carne_E6_MEASURE.csv",
        },
        ("L0", "500k"): {
            "CALI": "SinHeader_DT_L0/Med_500K_CALI.csv",
            "Vacio": "SinHeader_DT_L0/Med_500K_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L0/Med_500K_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L0/Med_500K_E6_MEASURE.csv",
        },
        ("L0", "1M"): {
            "CALI": "SinHeader_DT_L0/Med_1M_CALI.csv",
            "Vacio": "SinHeader_DT_L0/Med_1M_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L0/Med_1M_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L0/Med_1M_E6_MEASURE.csv",
            "E6_2": "SinHeader_DT_L0/Med_1M_E6_2_MEASURE.csv",
        },
        ("L1", "50k"): {
            "CALI": "SinHeader_DT_L1/Med_50K_CALI.csv",
            "Vacio": "SinHeader_DT_L1/Med_50K_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L1/Med_50K_Carne_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L1/Med_50K_Carne_E6_MEASURE.csv",
        },
        ("L1", "500k"): {
            "CALI": "SinHeader_DT_L1/Med_500K_CALI.csv",
            "Vacio": "SinHeader_DT_L1/Med_500K_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L1/Med_500K_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L1/Med_500K_E6_MEASURE.csv",
        },
        ("L1", "1M"): {
            "CALI": "SinHeader_DT_L1/Med_1M_CALI.csv",  # 3-col flagged; col0 ≈ Vacio
            "Vacio": "SinHeader_DT_L1/Med_1M_Vacio_MEASURE.csv",
            "E1": "SinHeader_DT_L1/Med_1M_E1_MEASURE.csv",
            "E6": "SinHeader_DT_L1/Med_1M_E6_MEASURE.csv",
            "E6_2": "SinHeader_DT_L1/Med_1M_E6_2_MEASURE.csv",
        },
    }
    dt: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {
        k: {ck: load_col0(cv) for ck, cv in v.items()} for k, v in dt_files.items()
    }

    # Load DF (frequency-difference) dataset: L0 and L1
    # Note: In DF folder, each inclusion (E1 or E6) has its own 10k CALI + Med_10k/50k/500k/1M!
    # IMPORTANT: verify whether DF E1_CALI vs E1_Med_10K is empty-vs-inclusion or empty-vs-empty!
    df_files = {
        ("L0", "E1"): {
            "CALI_10k": "SinHeader_DF_L0/DifFreq_Cali_10K_E1_CALI.csv",
            "10k": "SinHeader_DF_L0/DifFreq_Cali_10K_E1_Med_10K_MEASURE.csv",
            "50k": "SinHeader_DF_L0/DifFreq_Cali_10K_E1_Med_50K_MEASURE.csv",
            "500k": "SinHeader_DF_L0/DifFreq_Cali_10K_E1_Med_500K_MEASURE.csv",
            "1M": "SinHeader_DF_L0/DifFreq_Cali_10K_E1_Med_1M_MEASURE.csv",
        },
        ("L0", "E6"): {
            "CALI_10k": "SinHeader_DF_L0/DifFreq_Cali_10K_E6_CALI.csv",
            "10k": "SinHeader_DF_L0/DifFreq_Cali_10K_E6_Med_10K_MEASURE.csv",
            "50k": "SinHeader_DF_L0/DifFreq_Cali_10K_E6_Med_50K_MEASURE.csv",
            "500k": "SinHeader_DF_L0/DifFreq_Cali_10K_E6_Med_500K_MEASURE.csv",
            "1M": "SinHeader_DF_L0/DifFreq_Cali_10K_E6_Med_1M_MEASURE.csv",
        },
        ("L1", "E1"): {
            "CALI_10k": "SinHeader_DF_L1/DifFreq_Cali_10K_E1_CALI.CSV",
            "10k": "SinHeader_DF_L1/DifFreq_Cali_10K_E1_Med_10K_MEASURE.CSV",
            "50k": "SinHeader_DF_L1/DifFreq_Cali_10K_E1_Med_50K_MEASURE.CSV",
            "500k": "SinHeader_DF_L1/DifFreq_Cali_10K_E1_Med_500K_MEASURE.CSV",
            "1M": "SinHeader_DF_L1/DifFreq_Cali_10K_E1_Med_1M_MEASURE.CSV",
        },
        ("L1", "E6"): {
            "CALI_10k": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_CALI.CSV",
            "10k": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_Med_10K_MEASURE.CSV",
            "50k": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_Med_50K_MEASURE.CSV",
            "500k": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_Med_500K_MEASURE.CSV",
            "1M": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_Med_1M_MEASURE.CSV",
            "1M_2": "SinHeader_DF_L1/DifFreq_Cali_10K_E6_Med_1M_2_MEASURE.CSV",
        },
    }
    dfd: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {
        k: {ck: load_col0(cv) for ck, cv in v.items()} for k, v in df_files.items()
    }

    summary_rows = []
    # 1. Dynamic Range per condition (DT + DF)
    dr_records = []
    for (lvl, freq), d in sorted(dt.items()):
        for cond, v in sorted(d.items()):
            dr_records.append({
                "suite": "DT", "level": lvl, "freq": freq, "condition": cond,
                "min_mag": float(v.min()), "max_mag": float(v.max()),
                "median_mag": float(np.median(v)), "adc_dr_dB": dr_db(v),
            })
    for (lvl, inc), d in sorted(dfd.items()):
        for cond, v in sorted(d.items()):
            dr_records.append({
                "suite": "DF", "level": lvl, "freq": cond, "condition": f"{inc}_{cond}",
                "min_mag": float(v.min()), "max_mag": float(v.max()),
                "median_mag": float(np.median(v)), "adc_dr_dB": dr_db(v),
            })

    # 2. DT: tdEIT inclusion shift vs CALI/Vacio background floor & cross-level L0<->L1 SAR
    dt_analysis = []
    for lvl in ["L0", "L1"]:
        other = "L1" if lvl == "L0" else "L0"
        for freq in ["50k", "500k", "1M"]:
            d = dt[(lvl, freq)]
            d_oth = dt[(other, freq)]
            # Background stability: Vacio vs CALI (same level)
            _, bg_cali_vacio = td_pct(d["Vacio"], d["CALI"])
            # Cross-level background shift: other_level Vacio vs this_level CALI (and other CALI vs this CALI)
            _, bg_xlvl_vac = td_pct(d_oth["Vacio"], d["CALI"])
            _, bg_xlvl_cali = td_pct(d_oth["CALI"], d["CALI"])
            # Inclusion shifts vs same-level CALI & Vacio
            for inc in ["E1", "E6"] + (["E6_2"] if "E6_2" in d else []):
                diff_same, pct_same_cali = td_pct(d[inc], d["CALI"])
                _, pct_same_vac = td_pct(d[inc], d["Vacio"])
                # Cross-level: use other level's CALI as ref for this level's inclusion
                _, pct_xlvl_cali = td_pct(d[inc], d_oth["CALI"])
                sar_same = pct_same_cali / max(bg_cali_vacio, 1e-12)
                sar_xlvl = pct_same_cali / max(bg_xlvl_vac, 1e-12)
                dt_analysis.append({
                    "mode": "tdEIT",
                    "level": lvl,
                    "freq": freq,
                    "target": inc,
                    "ref_same": "CALI",
                    "shift_vs_CALI_pct": pct_same_cali,
                    "shift_vs_Vacio_pct": pct_same_vac,
                    "bg_CALI_vs_Vacio_pct": bg_cali_vacio,
                    "bg_cross_level_Vacio_pct": bg_xlvl_vac,
                    "bg_cross_level_CALI_pct": bg_xlvl_cali,
                    "shift_cross_level_ref_pct": pct_xlvl_cali,
                    "sar_same_level": sar_same,
                    "sar_cross_level_bg": sar_xlvl,
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_same)) + 1),
                    "peak_signed_pct": float(100.0 * diff_same[np.argmax(np.abs(diff_same))] / d["CALI"][np.argmax(np.abs(diff_same))]),
                    "note": "DT_L1_1M_CALI_3COL_FLAG" if (lvl == "L1" and freq == "1M") else "",
                })
                summary_rows.append({
                    "mode": "tdEIT", "level": lvl, "freq_pair": freq, "target": inc,
                    "raw_or_td_pct": round(pct_same_cali, 4),
                    "fdW_pct": "", "fdC_pct": "",
                    "bg_same_pct": round(bg_cali_vacio, 4),
                    "bg_cross_lvl_pct": round(bg_xlvl_vac, 4),
                    "sar_same": round(sar_same, 3),
                    "sar_cross_lvl": round(sar_xlvl, 3),
                    "snr_0dB_eq": round(snr_db_from_pct(pct_same_cali), 2),
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_same)) + 1),
                    "note": "DT_L1_1M_CALI_3COL_FLAG" if (lvl == "L1" and freq == "1M") else "MAG_ONLY",
                })

    # Repeatability check inside DT (E6 vs E6_2 at 1M) and DF (L1 E6 1M vs 1M_2)
    repeats = {
        "DT_L0_1M_E6_vs_E6_2_pct": rel_l2_pct(dt[("L0", "1M")]["E6_2"], dt[("L0", "1M")]["E6"]),
        "DT_L1_1M_E6_vs_E6_2_pct": rel_l2_pct(dt[("L1", "1M")]["E6_2"], dt[("L1", "1M")]["E6"]),
        "DF_L1_E6_1M_vs_1M_2_pct": rel_l2_pct(dfd[("L1", "E6")]["1M_2"], dfd[("L1", "E6")]["1M"]),
        "DF_L0_E1_CALI10k_vs_Med10k_pct": rel_l2_pct(dfd[("L0", "E1")]["10k"], dfd[("L0", "E1")]["CALI_10k"]),
        "DF_L0_E6_CALI10k_vs_Med10k_pct": rel_l2_pct(dfd[("L0", "E6")]["10k"], dfd[("L0", "E6")]["CALI_10k"]),
        "DF_L1_E1_CALI10k_vs_Med10k_pct": rel_l2_pct(dfd[("L1", "E1")]["10k"], dfd[("L1", "E1")]["CALI_10k"]),
        "DF_L1_E6_CALI10k_vs_Med10k_pct": rel_l2_pct(dfd[("L1", "E6")]["10k"], dfd[("L1", "E6")]["CALI_10k"]),
    }

    # 3. DF: fdEIT (10k -> 50k/500k/1M) using DF series AND cross-calibrated with DT empty tank!
    # Check what Read_Me2 says: DF CALI_10k vs Med_10k is the "no-inclusion" self-reference (diff ~1-2%!).
    # So we test:
    # (a) Weighted fdW(10k_Med -> f_Med) inside DF (no empty tank at f2 needed)
    # (b) Calibrated fdC(10k_Med -> f_Med) using DT's empty tank Vacio/CALI (Wait: DT has NO 10k!
    #     So we can use DF's CALI_10k as r_f1 and DT's Vacio(f2) as r_f2 ONLY as cross-session test,
    #     AND also test 50k -> 500k and 50k -> 1M purely inside DT where BOTH CALI and Vacio exist!)
    fd_analysis = []
    # 3a. Pure DF fdW (10k -> 50k, 500k, 1M) + self-baseline (10k -> 10k)
    for lvl in ["L0", "L1"]:
        for inc in ["E1", "E6"]:
            d = dfd[(lvl, inc)]
            _, bg_self_10k = td_pct(d["10k"], d["CALI_10k"])
            for f2 in ["50k", "500k", "1M"]:
                diff_fdw, pct_fdw = fd_weighted_pct(d["10k"], d[f2])
                diff_raw, pct_raw = td_pct(d[f2], d["CALI_10k"])
                # Also cross-calibrate using DT Vacio(f2) / DF CALI_10k
                _, pct_fdc_xl = fd_calibrated_pct(d["10k"], d[f2], d["CALI_10k"], dt[(lvl, f2)]["Vacio"])
                # Background ratio inside DF (fdW vs 10k self-diff)
                sar_self = pct_fdw / max(bg_self_10k, 1e-12)
                fd_analysis.append({
                    "mode": "fdEIT_DF_10k_to_f2",
                    "level": lvl,
                    "freq_pair": f"10k->{f2}",
                    "target": inc,
                    "raw_vs_CALI10k_pct": pct_raw,
                    "fdW_pct": pct_fdw,
                    "fdC_cross_DT_Vacio_pct": pct_fdc_xl,
                    "bg_CALI10k_vs_Med10k_pct": bg_self_10k,
                    "sar_fdW_vs_self10k": sar_self,
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_fdw)) + 1),
                    "note": "DF_NO_100KHZ_MAG_ONLY",
                })
                summary_rows.append({
                    "mode": "fdEIT_DF", "level": lvl, "freq_pair": f"10k->{f2}", "target": inc,
                    "raw_or_td_pct": round(pct_raw, 4),
                    "fdW_pct": round(pct_fdw, 4),
                    "fdC_pct": round(pct_fdc_xl, 4),
                    "bg_same_pct": round(bg_self_10k, 4),
                    "bg_cross_lvl_pct": "",
                    "sar_same": round(sar_self, 3),
                    "sar_cross_lvl": "",
                    "snr_0dB_eq": round(snr_db_from_pct(pct_fdw), 2),
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_fdw)) + 1),
                    "note": "NO_100KHZ_CROSS_SESSION_c_i",
                })

    # 3b. Pure DT calibrated fdEIT (50k -> 500k and 50k -> 1M) using SAME-LEVEL CALI vs cross-level CALI!
    # This is the cleanest same-session, real c_i calibration & L0<->L1 transfer test!
    dt_fd_analysis = []
    for lvl in ["L0", "L1"]:
        other = "L1" if lvl == "L0" else "L0"
        for f1, f2 in [("50k", "500k"), ("50k", "1M"), ("500k", "1M")]:
            d1, d2 = dt[(lvl, f1)], dt[(lvl, f2)]
            o1, o2 = dt[(other, f1)], dt[(other, f2)]
            # Empty-tank background residual under same-level c_i (apply CALI c_i to Vacio!)
            _, bg_fdw_empty = fd_weighted_pct(d1["Vacio"], d2["Vacio"])
            _, bg_fdc_same = fd_calibrated_pct(d1["Vacio"], d2["Vacio"], d1["CALI"], d2["CALI"])
            # Cross-level background residual: apply other-level CALI c_i to this-level Vacio!
            _, bg_fdc_xlvl_vac = fd_calibrated_pct(d1["Vacio"], d2["Vacio"], o1["CALI"], o2["CALI"])
            _, bg_fdc_xlvl_cali = fd_calibrated_pct(d1["CALI"], d2["CALI"], o1["CALI"], o2["CALI"])
            for inc in ["E1", "E6"]:
                diff_fdw, pct_fdw = fd_weighted_pct(d1[inc], d2[inc])
                diff_fdc_s, pct_fdc_s = fd_calibrated_pct(d1[inc], d2[inc], d1["CALI"], d2["CALI"])
                diff_fdc_x, pct_fdc_x = fd_calibrated_pct(d1[inc], d2[inc], o1["CALI"], o2["CALI"])
                sar_same = pct_fdc_s / max(bg_fdc_same, 1e-12)
                sar_xlvl = pct_fdc_x / max(bg_fdc_xlvl_vac, 1e-12)
                dt_fd_analysis.append({
                    "mode": "fdEIT_DT_c_i",
                    "level": lvl,
                    "freq_pair": f"{f1}->{f2}",
                    "target": inc,
                    "fdW_pct": pct_fdw,
                    "fdC_same_pct": pct_fdc_s,
                    "fdC_cross_lvl_ci_pct": pct_fdc_x,
                    "bg_fdW_empty_pct": bg_fdw_empty,
                    "bg_fdC_same_CALI_to_Vacio_pct": bg_fdc_same,
                    "bg_fdC_cross_lvl_ci_to_Vacio_pct": bg_fdc_xlvl_vac,
                    "bg_fdC_cross_lvl_ci_to_CALI_pct": bg_fdc_xlvl_cali,
                    "sar_fdC_same": sar_same,
                    "sar_fdC_cross_lvl": sar_xlvl,
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_fdc_s)) + 1),
                    "note": "DT_L1_1M_CALI_3COL_FLAG" if (lvl == "L1" and f2 == "1M") else "",
                })
                summary_rows.append({
                    "mode": "fdEIT_DT_ci", "level": lvl, "freq_pair": f"{f1}->{f2}", "target": inc,
                    "raw_or_td_pct": "",
                    "fdW_pct": round(pct_fdw, 4),
                    "fdC_pct": round(pct_fdc_s, 4),
                    "bg_same_pct": round(bg_fdc_same, 4),
                    "bg_cross_lvl_pct": round(bg_fdc_xlvl_vac, 4),
                    "sar_same": round(sar_same, 3),
                    "sar_cross_lvl": round(sar_xlvl, 3),
                    "snr_0dB_eq": round(snr_db_from_pct(pct_fdc_s), 2),
                    "peak_ch_1idx": int(np.argmax(np.abs(diff_fdc_s)) + 1),
                    "note": "DT_L1_1M_CALI_3COL_FLAG" if (lvl == "L1" and f2 == "1M") else "SAME_SESSION_ci",
                })

    # 4. E1 (Read_Me: E16) vs E6 cosine similarity & spatial separation
    sep_checks = []
    for lvl in ["L0", "L1"]:
        for freq in ["50k", "500k", "1M"]:
            d = dt[(lvl, freq)]
            de1, _ = td_pct(d["E1"], d["CALI"])
            de6, _ = td_pct(d["E6"], d["CALI"])
            sep_checks.append({
                "mode": "tdEIT", "level": lvl, "freq": freq,
                "cos_E1_E6": cosine_sim(de1, de6),
                "peak_E1_1idx": int(np.argmax(np.abs(de1)) + 1),
                "peak_E6_1idx": int(np.argmax(np.abs(de6)) + 1),
            })
        for f1, f2 in [("50k", "500k"), ("50k", "1M")]:
            d1, d2 = dt[(lvl, f1)], dt[(lvl, f2)]
            de1, _ = fd_calibrated_pct(d1["E1"], d2["E1"], d1["CALI"], d2["CALI"])
            de6, _ = fd_calibrated_pct(d1["E6"], d2["E6"], d1["CALI"], d2["CALI"])
            sep_checks.append({
                "mode": "fdEIT_DT_ci", "level": lvl, "freq": f"{f1}->{f2}",
                "cos_E1_E6": cosine_sim(de1, de6),
                "peak_E1_1idx": int(np.argmax(np.abs(de1)) + 1),
                "peak_E6_1idx": int(np.argmax(np.abs(de6)) + 1),
            })

    # Check cross-level shift between L0 and L1 CALI/Vacio
    xlvl_dr = {
        "dt_L0_50k_DR_dB": dr_db(dt[("L0", "50k")]["CALI"]),
        "dt_L1_50k_DR_dB": dr_db(dt[("L1", "50k")]["CALI"]),
        "df_L0_10k_E1_DR_dB": dr_db(dfd[("L0", "E1")]["CALI_10k"]),
        "df_L1_10k_E1_DR_dB": dr_db(dfd[("L1", "E1")]["CALI_10k"]),
        "min_DR_dB_all": min(r["adc_dr_dB"] for r in dr_records),
        "max_DR_dB_all": max(r["adc_dr_dB"] for r in dr_records),
        "median_DR_dB_all": float(np.median([r["adc_dr_dB"] for r in dr_records])),
    }

    # Check CALI vs Vacio cross-level L0->L1 for 50k/500k/1M
    xlvl_bg_table = {}
    for freq in ["50k", "500k", "1M"]:
        xlvl_bg_table[freq] = {
            "L0_CALI_vs_Vacio_pct": rel_l2_pct(dt[("L0", freq)]["Vacio"], dt[("L0", freq)]["CALI"]),
            "L1_CALI_vs_Vacio_pct": rel_l2_pct(dt[("L1", freq)]["Vacio"], dt[("L1", freq)]["CALI"]),
            "L0_vs_L1_Vacio_pct": rel_l2_pct(dt[("L1", freq)]["Vacio"], dt[("L0", freq)]["Vacio"]),
            "L0_vs_L1_CALI_pct": rel_l2_pct(dt[("L1", freq)]["CALI"], dt[("L0", freq)]["CALI"]),
        }

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    payload = {
        "record_id": "18407993",
        "doi": "10.5281/zenodo.18407993",
        "license": "cc-by-4.0",
        "schema_flags": {
            "modality": "MAGNITUDE_ONLY",
            "pair_order": "PAIR_ORDER_UNVERIFIED (104 rows, no pair labels)",
            "units": "UNVERIFIED (col0 ~143-1051)",
            "col1_corr_col0_range": [float(min(corrs)), float(max(corrs))],
            "col1_max_err_from_1_over_1024_grid": float(max(max_q_err)),
            "flagged_files": flagged_files,
            "missing_100kHz": True,
            "filename_note": "Read_Me2.txt says E16; CSV filenames use E1",
        },
        "dr_summary": xlvl_dr,
        "dr_records": dr_records,
        "repeats_and_self_checks": repeats,
        "cross_level_backgrounds": xlvl_bg_table,
        "dt_analysis": dt_analysis,
        "df_analysis": fd_analysis,
        "dt_fd_ci_analysis": dt_fd_analysis,
        "e1_vs_e6_separation": sep_checks,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Concise stdout summary
    print("=== 18407993 ANALYSIS SUMMARY ===")
    print(f"Files: {len(all_csvs)} | flagged: {flagged_files}")
    print(f"col1 vs col0 corr range: [{min(corrs):.4f}, {max(corrs):.4f}] | max |col1*1024-round|={max(max_q_err):.4f}")
    print(f"ADC DR (all 47 conditions): min={xlvl_dr['min_DR_dB_all']:.2f} dB, med={xlvl_dr['median_DR_dB_all']:.2f} dB, max={xlvl_dr['max_DR_dB_all']:.2f} dB")
    print("\nRepeats & DF self-checks:")
    for k, v in repeats.items():
        print(f"  {k}: {v:.3f}%")
    print("\nCross-level background shifts (CALI/Vacio):")
    for f, vals in xlvl_bg_table.items():
        print(f"  {f}: L0 C-V={vals['L0_CALI_vs_Vacio_pct']:.2f}%, L1 C-V={vals['L1_CALI_vs_Vacio_pct']:.2f}%, L0-L1 Vac={vals['L0_vs_L1_Vacio_pct']:.2f}%, L0-L1 CALI={vals['L0_vs_L1_CALI_pct']:.2f}%")
    print("\nDT tdEIT (E1/E6 vs CALI, same vs cross-level BG):")
    for r in dt_analysis:
        if r["target"] in ("E1", "E6"):
            print(f"  {r['level']} {r['freq']:4s} {r['target']}: shift={r['shift_vs_CALI_pct']:6.2f}% | bg_same={r['bg_CALI_vs_Vacio_pct']:4.2f}% (SAR={r['sar_same_level']:5.2f}) | bg_xlvl={r['bg_cross_level_Vacio_pct']:5.2f}% (SAR={r['sar_cross_level_bg']:4.2f}) | pk={r['peak_ch_1idx']:3d} {r['note']}")
    print("\nDF fdW (10k -> 50k/500k/1M, NO 100kHz!):")
    for r in fd_analysis:
        print(f"  {r['level']} {r['freq_pair']:8s} {r['target']}: raw={r['raw_vs_CALI10k_pct']:5.2f}% | fdW={r['fdW_pct']:5.2f}% | fdC(xDT)={r['fdC_cross_DT_Vacio_pct']:5.2f}% | bg_self={r['bg_CALI10k_vs_Med10k_pct']:4.2f}% (SAR={r['sar_fdW_vs_self10k']:5.2f})")
    print("\nDT same-session c_i fdEIT (50k->500k, 50k->1M, 500k->1M):")
    for r in dt_fd_analysis:
        print(f"  {r['level']} {r['freq_pair']:8s} {r['target']}: fdW={r['fdW_pct']:5.2f}% | fdC_s={r['fdC_same_pct']:5.2f}% (bg={r['bg_fdC_same_CALI_to_Vacio_pct']:4.2f}%, SAR={r['sar_fdC_same']:5.2f}) | fdC_xlvl={r['fdC_cross_lvl_ci_pct']:5.2f}% (bg={r['bg_fdC_cross_lvl_ci_to_Vacio_pct']:5.2f}%, SAR={r['sar_fdC_cross_lvl']:4.2f}) {r['note']}")
    print("\nE1 vs E6 spatial separation (cosine):")
    for r in sep_checks:
        print(f"  {r['mode']:11s} {r['level']} {r['freq']:8s}: cos={r['cos_E1_E6']:+.3f} (pk E1={r['peak_E1_1idx']}, E6={r['peak_E6_1idx']})")


if __name__ == "__main__":
    main()
