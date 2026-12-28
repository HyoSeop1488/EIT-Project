"""Step 1 — Exp A: Empirical measurement, ADC DR, repeatability SNR, drift,
inter-channel correlation, reciprocity, and pattern-subset audit on Zenodo 24120439
(KIT4 AgarCylinderPhantom & KIT5 HeadPhantom).

Zero execution of downloaded third-party scripts; read-only HDF5/MAT loading.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

import h5py
import numpy as np
import scipy.io

REPO_DIR = pathlib.Path("/content/EIT-Project")
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_kit4_kit5_val"
EXT = OUT_DIR / "lit_cache/extracted"
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_h5_mat(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, str]:
    with h5py.File(path, "r") as f:
        V = np.asarray(f["voltages_matrix"][()], dtype=np.float64)
        I = np.asarray(f["currents_matrix"][()], dtype=np.float64)
        u_raw = f["units_info"][()]
        units = "".join(chr(int(c)) for c in np.ravel(u_raw))
    return V, I, units


def adc_dr_db(arr: np.ndarray, eps: float = 1e-12) -> tuple[float, float, float]:
    """Compute min|V|, max|V| (excluding exact 0), and empirical ADC DR = 20*log10(max/min)."""
    a = np.abs(arr).ravel()
    nz = a[a > eps]
    if nz.size == 0:
        return 0.0, 0.0, 0.0
    vmin = float(nz.min())
    vmax = float(nz.max())
    return vmin, vmax, float(20.0 * np.log10(vmax / vmin))


def compute_bipolar_adj208(V: np.ndarray, I: np.ndarray, rows: range) -> tuple[np.ndarray, np.ndarray]:
    """Extract standard non-current-carrying bipolar adjacent pairs (V_c - V_d) for given exc rows."""
    n_el = V.shape[1]
    vals = []
    pairs = []
    for r in rows:
        a = int(np.argmax(I[r]))
        b = int(np.argmin(I[r]))
        for c in range(n_el):
            d = (c + 1) % n_el
            if c in (a, b) or d in (a, b):
                continue
            vals.append(V[r, c] - V[r, d])
            pairs.append((a, b, c, d))
    return np.asarray(vals, dtype=np.float64), np.asarray(pairs, dtype=np.int64)


def compute_reciprocity_4wire(V: np.ndarray, I: np.ndarray, row_subset: list[int] | None = None) -> dict:
    """Compute 4-wire transfer impedance reciprocity |Z_ab,cd - Z_cd,ab| / max(|Z_ab,cd|, |Z_cd,ab|)."""
    rows = list(range(V.shape[0])) if row_subset is None else list(row_subset)
    ex_ab = []
    amps = []
    for r in rows:
        a = int(np.argmax(I[r]))
        b = int(np.argmin(I[r]))
        ex_ab.append((a, b))
        amps.append(float(I[r, a]))
    errs_rel = []
    errs_abs = []
    for idx_i in range(len(rows)):
        ri = rows[idx_i]
        ai, bi = ex_ab[idx_i]
        ii = amps[idx_i]
        for idx_j in range(idx_i + 1, len(rows)):
            rj = rows[idx_j]
            aj, bj = ex_ab[idx_j]
            ij = amps[idx_j]
            if len({ai, bi, aj, bj}) < 4:
                continue
            zij = (V[ri, aj] - V[ri, bj]) / ii
            zji = (V[rj, ai] - V[rj, bi]) / ij
            diff = abs(zij - zji)
            denom = max(abs(zij), abs(zji), 1e-12)
            errs_abs.append(diff)
            errs_rel.append(diff / denom)
    if not errs_rel:
        return {"n_pairs": 0, "med_rel_pct": np.nan, "p95_rel_pct": np.nan, "max_rel_pct": np.nan, "med_abs_ohm": np.nan}
    ea = np.asarray(errs_rel, dtype=np.float64) * 100.0
    eabs = np.asarray(errs_abs, dtype=np.float64) * 1e3  # V/mA = kOhm -> *1000 = Ohm
    return {
        "n_pairs": int(ea.size),
        "med_rel_pct": float(np.median(ea)),
        "p95_rel_pct": float(np.percentile(ea, 95)),
        "max_rel_pct": float(np.max(ea)),
        "med_abs_ohm": float(np.median(eabs)),
    }


def main() -> None:
    rows_out: list[dict] = []

    # ------------------------------------------------------------------
    # 1. KIT4 AgarCylinderPhantom (16 el, 79 x 16 = 1,264 ch)
    # ------------------------------------------------------------------
    k4_dir = EXT / "AgarCylinderPhantom/AgarCylinderPhantom/Data"
    V4_ref, I4_ref, u4 = load_h5_mat(k4_dir / "1o0_AgarCylinderPhantom_NoInc.mat")
    V4_tgt, I4_tgt, _ = load_h5_mat(k4_dir / "1o1_AgarCylinderPhantom_2Incs.mat")

    k4_subsets = {
        "full_1264": list(range(79)),
        "adj_d1_rows0_15": list(range(0, 16)),
        "skip1_d2_rows16_31": list(range(16, 32)),
        "skip2_d3_rows32_47": list(range(32, 48)),
        "skip3_d4_rows48_63": list(range(48, 64)),
        "all_against_0_rows64_78": list(range(64, 79)),
    }

    for sub_name, rlist in k4_subsets.items():
        vr = V4_ref[rlist].ravel()
        vt = V4_tgt[rlist].ravel()
        vmin_r, vmax_r, dr_r = adc_dr_db(vr)
        vmin_t, vmax_t, dr_t = adc_dr_db(vt)
        rel_shift = float(np.linalg.norm(vt - vr) / np.linalg.norm(vr)) * 100.0
        rec_r = compute_reciprocity_4wire(V4_ref, I4_ref, rlist)
        rec_t = compute_reciprocity_4wire(V4_tgt, I4_tgt, rlist)
        rows_out.append({
            "tank": "KIT4_AgarCylinder",
            "n_el": 16,
            "freq_khz": "UNKNOWN",
            "modality": "SINGLE_FREQ_REAL_MAG_OR_INPHASE",
            "condition": "1o1_2Incs_vs_1o0_NoInc",
            "skull": "NoSkull",
            "pattern": sub_name,
            "n_ch": int(vr.size),
            "I_pk_mA": float(np.max(np.abs(I4_ref[rlist]))),
            "min_abs_V_ref": vmin_r,
            "max_abs_V_ref": vmax_r,
            "adc_dr_ref_dB": dr_r,
            "adc_dr_tgt_dB": dr_t,
            "nan_inf_zero_ref": int(np.isnan(vr).sum() + np.isinf(vr).sum() + (vr == 0).sum()),
            "nan_inf_zero_tgt": int(np.isnan(vt).sum() + np.isinf(vt).sum() + (vt == 0).sum()),
            "rel_shift_pct": rel_shift,
            "snr_0db_equiv_dB": float(-20.0 * np.log10(max(rel_shift / 100.0, 1e-15))),
            "repeat_diff_pct": np.nan,
            "repeat_snr_dB": np.nan,
            "repeat_mean_abs_corr": np.nan,
            "recip_n_pairs": rec_r["n_pairs"],
            "recip_ref_med_pct": rec_r["med_rel_pct"],
            "recip_ref_p95_pct": rec_r["p95_rel_pct"],
            "recip_ref_max_pct": rec_r["max_rel_pct"],
            "recip_ref_med_ohm": rec_r["med_abs_ohm"],
            "recip_tgt_med_pct": rec_t["med_rel_pct"],
        })

    # Also log exact bipolar adj_d1 (208 ch) and non-current-carrying single-ended (224 ch) for KIT4
    v4_r_bip, _ = compute_bipolar_adj208(V4_ref, I4_ref, range(16))
    v4_t_bip, _ = compute_bipolar_adj208(V4_tgt, I4_tgt, range(16))
    vmin_rb, vmax_rb, dr_rb = adc_dr_db(v4_r_bip)
    _, _, dr_tb = adc_dr_db(v4_t_bip)
    rel_bip = float(np.linalg.norm(v4_t_bip - v4_r_bip) / np.linalg.norm(v4_r_bip)) * 100.0
    rows_out.append({
        "tank": "KIT4_AgarCylinder",
        "n_el": 16,
        "freq_khz": "UNKNOWN",
        "modality": "SINGLE_FREQ_REAL_MAG_OR_INPHASE",
        "condition": "1o1_2Incs_vs_1o0_NoInc",
        "skull": "NoSkull",
        "pattern": "adj_d1_bipolar_208ch",
        "n_ch": int(v4_r_bip.size),
        "I_pk_mA": float(np.max(np.abs(I4_ref[:16]))),
        "min_abs_V_ref": vmin_rb,
        "max_abs_V_ref": vmax_rb,
        "adc_dr_ref_dB": dr_rb,
        "adc_dr_tgt_dB": dr_tb,
        "nan_inf_zero_ref": int(np.isnan(v4_r_bip).sum() + np.isinf(v4_r_bip).sum() + (v4_r_bip == 0).sum()),
        "nan_inf_zero_tgt": int(np.isnan(v4_t_bip).sum() + np.isinf(v4_t_bip).sum() + (v4_t_bip == 0).sum()),
        "rel_shift_pct": rel_bip,
        "snr_0db_equiv_dB": float(-20.0 * np.log10(max(rel_bip / 100.0, 1e-15))),
        "repeat_diff_pct": np.nan,
        "repeat_snr_dB": np.nan,
        "repeat_mean_abs_corr": np.nan,
        "recip_n_pairs": rows_out[1]["recip_n_pairs"],
        "recip_ref_med_pct": rows_out[1]["recip_ref_med_pct"],
        "recip_ref_p95_pct": rows_out[1]["recip_ref_p95_pct"],
        "recip_ref_max_pct": rows_out[1]["recip_ref_max_pct"],
        "recip_ref_med_ohm": rows_out[1]["recip_ref_med_ohm"],
        "recip_tgt_med_pct": rows_out[1]["recip_tgt_med_pct"],
    })

    # Also log 4-wire bipolar subsets for skip1 (d2), skip2 (d3), skip3 (d4)
    for label, r_range in [("skip1_d2_bipolar_192", range(16, 32)), ("skip2_d3_bipolar_192", range(32, 48)), ("skip3_d4_bipolar_192", range(48, 64))]:
        vr_b, _ = compute_bipolar_adj208(V4_ref, I4_ref, r_range)
        vt_b, _ = compute_bipolar_adj208(V4_tgt, I4_tgt, r_range)
        # Note: compute_bipolar_adj208 uses adj meas (c, c+1) excluding current-carrying c,d
        # Filter to clean exact non-current-carrying adj-meas (count = 16*12 = 192 for d>=2)
        vmn, vmx, drr = adc_dr_db(vr_b)
        _, _, drt = adc_dr_db(vt_b)
        rs = float(np.linalg.norm(vt_b - vr_b) / np.linalg.norm(vr_b)) * 100.0
        rows_out.append({
            "tank": "KIT4_AgarCylinder",
            "n_el": 16,
            "freq_khz": "UNKNOWN",
            "modality": "SINGLE_FREQ_REAL_MAG_OR_INPHASE",
            "condition": "1o1_2Incs_vs_1o0_NoInc",
            "skull": "NoSkull",
            "pattern": f"{label}_adjmeas",
            "n_ch": int(vr_b.size),
            "I_pk_mA": float(np.max(np.abs(I4_ref[list(r_range)]))),
            "min_abs_V_ref": vmn,
            "max_abs_V_ref": vmx,
            "adc_dr_ref_dB": drr,
            "adc_dr_tgt_dB": drt,
            "nan_inf_zero_ref": 0,
            "nan_inf_zero_tgt": 0,
            "rel_shift_pct": rs,
            "snr_0db_equiv_dB": float(-20.0 * np.log10(max(rs / 100.0, 1e-15))),
            "repeat_diff_pct": np.nan,
            "repeat_snr_dB": np.nan,
            "repeat_mean_abs_corr": np.nan,
            "recip_n_pairs": 0,
            "recip_ref_med_pct": np.nan,
            "recip_ref_p95_pct": np.nan,
            "recip_ref_max_pct": np.nan,
            "recip_ref_med_ohm": np.nan,
            "recip_tgt_med_pct": np.nan,
        })

    # ------------------------------------------------------------------
    # 2. KIT5 HeadPhantom (32 el, 64 x 32 = 2,048 ch)
    # ------------------------------------------------------------------
    k5_dir = EXT / "HeadPhantom/HeadPhantom/Data"
    k5_patterns = {
        "full_2048": list(range(64)),
        "skip5_d6_rows0_15": list(range(0, 16)),
        "non_uniform_rows16_31": list(range(16, 32)),
        "skip1_d2_rows32_47": list(range(32, 48)),
        "skip3_d4_rows48_63": list(range(48, 64)),
    }

    # Pairs: (cond_name, skull, ref_file(s), tgt_file(s))
    k5_cases = [
        ("Middle_SmallInc", "NoSkull", ["3o10_HeadPhantom_Middle_NoInc_1.mat", "3o10_HeadPhantom_Middle_NoInc_2.mat"],
         ["3o11_HeadPhantom_Middle_SmallInc_1.mat", "3o11_HeadPhantom_Middle_SmallInc_2.mat"]),
        ("Middle_LargeInc", "NoSkull", ["3o10_HeadPhantom_Middle_NoInc_1.mat", "3o10_HeadPhantom_Middle_NoInc_2.mat"],
         ["3o12_HeadPhantom_Middle_LargeInc_1.mat", "3o12_HeadPhantom_Middle_LargeInc_2.mat"]),
        ("Middle_SmallInc", "Skull", ["3o13_HeadPhantom_Middle_Skull_NoInc_1.mat", "3o13_HeadPhantom_Middle_Skull_NoInc_2.mat"],
         ["3o14_HeadPhantom_Middle_Skull_SmallInc_1.mat", "3o14_HeadPhantom_Middle_Skull_SmallInc_2.mat"]),
        ("Middle_LargeInc", "Skull", ["3o13_HeadPhantom_Middle_Skull_NoInc_1.mat", "3o13_HeadPhantom_Middle_Skull_NoInc_2.mat"],
         ["3o15_HeadPhantom_Middle_Skull_LargeInc_1.mat", "3o15_HeadPhantom_Middle_Skull_LargeInc_2.mat"]),
        ("Back_SmallInc", "NoSkull", ["3o20_HeadPhantom_Back_NoInc.mat"], ["3o21_HeadPhantom_Back_SmallInc.mat"]),
        ("Back_LargeInc", "NoSkull", ["3o20_HeadPhantom_Back_NoInc.mat"], ["3o22_HeadPhantom_Back_LargeInc.mat"]),
        ("Back_SmallInc", "Skull", ["3o23_HeadPhantom_Back_Skull_NoInc.mat"], ["3o24_HeadPhantom_Back_Skull_SmallInc.mat"]),
        ("Back_LargeInc", "Skull", ["3o23_HeadPhantom_Back_Skull_NoInc.mat"], ["3o25_HeadPhantom_Back_Skull_LargeInc.mat"]),
        ("Front_SmallInc", "NoSkull", ["3o30_HeadPhantom_Front_NoInc.mat"], ["3o31_HeadPhantom_Front_SmallInc.mat"]),
        ("Front_LargeInc", "NoSkull", ["3o30_HeadPhantom_Front_NoInc.mat"], ["3o32_HeadPhantom_Front_LargeInc.mat"]),
        ("Front_SmallInc", "Skull", ["3o33_HeadPhantom_Front_Skull_NoInc_1.mat", "3o33_HeadPhantom_Front_Skull_NoInc_2.mat"],
         ["3o34_HeadPhantom_Front_Skull_SmallInc_1.mat", "3o34_HeadPhantom_Front_Skull_SmallInc_2.mat"]),
        ("Front_LargeInc", "Skull", ["3o33_HeadPhantom_Front_Skull_NoInc_1.mat", "3o33_HeadPhantom_Front_Skull_NoInc_2.mat"],
         ["3o35_HeadPhantom_Front_Skull_LargeInc_1.mat", "3o35_HeadPhantom_Front_Skull_LargeInc_2.mat"]),
    ]

    # Pre-load all KIT5 files
    k5_cache = {}
    for p in sorted(k5_dir.glob("3o*.mat")):
        if not p.name.startswith("._"):
            k5_cache[p.name] = load_h5_mat(p)

    # Check if 3o20 and 3o30 are byte/value identical
    diff_20_30 = float(np.linalg.norm(k5_cache["3o20_HeadPhantom_Back_NoInc.mat"][0] - k5_cache["3o30_HeadPhantom_Front_NoInc.mat"][0]))
    print(f"KIT5 check: ||3o20 - 3o30|| = {diff_20_30:.3e}")

    # Compute repeatability residuals across ALL 9 duplicate pairs in KIT5
    dup_pairs = [
        ("3o10_Middle_NoInc", "3o10_HeadPhantom_Middle_NoInc_1.mat", "3o10_HeadPhantom_Middle_NoInc_2.mat"),
        ("3o11_Middle_Small", "3o11_HeadPhantom_Middle_SmallInc_1.mat", "3o11_HeadPhantom_Middle_SmallInc_2.mat"),
        ("3o12_Middle_Large", "3o12_HeadPhantom_Middle_LargeInc_1.mat", "3o12_HeadPhantom_Middle_LargeInc_2.mat"),
        ("3o13_Middle_Skull_NoInc", "3o13_HeadPhantom_Middle_Skull_NoInc_1.mat", "3o13_HeadPhantom_Middle_Skull_NoInc_2.mat"),
        ("3o14_Middle_Skull_Small", "3o14_HeadPhantom_Middle_Skull_SmallInc_1.mat", "3o14_HeadPhantom_Middle_Skull_SmallInc_2.mat"),
        ("3o15_Middle_Skull_Large", "3o15_HeadPhantom_Middle_Skull_LargeInc_1.mat", "3o15_HeadPhantom_Middle_Skull_LargeInc_2.mat"),
        ("3o33_Front_Skull_NoInc", "3o33_HeadPhantom_Front_Skull_NoInc_1.mat", "3o33_HeadPhantom_Front_Skull_NoInc_2.mat"),
        ("3o34_Front_Skull_Small", "3o34_HeadPhantom_Front_Skull_SmallInc_1.mat", "3o34_HeadPhantom_Front_Skull_SmallInc_2.mat"),
        ("3o35_Front_Skull_Large", "3o35_HeadPhantom_Front_Skull_LargeInc_1.mat", "3o35_HeadPhantom_Front_Skull_LargeInc_2.mat"),
    ]
    dup_stats = []
    res_mat = []
    res_mat_norm = []
    print("\n=== KIT5 REPEATABILITY ACROSS 9 DUPLICATE PAIRS (full 2,048 ch) ===")
    for label, f1, f2 in dup_pairs:
        v1 = k5_cache[f1][0].ravel()
        v2 = k5_cache[f2][0].ravel()
        d = v2 - v1
        rel = float(np.linalg.norm(d) / np.linalg.norm(v1))
        # Also per-pair sigma estimate (var(v2-v1) = 2 * sigma^2 for independent draws)
        snr_pair = float(-20.0 * np.log10(max(rel, 1e-15)))
        snr_single = float(snr_pair + 3.0103)  # sqrt(2) factor -> single frame noise std
        drift_signed = float((np.linalg.norm(v2) - np.linalg.norm(v1)) / np.linalg.norm(v1)) * 100.0
        # Check current drift too!
        i1 = k5_cache[f1][1].ravel()
        i2 = k5_cache[f2][1].ravel()
        i_rel = float(np.linalg.norm(i2 - i1) / np.linalg.norm(i1)) * 100.0
        res_mat.append(d)
        res_mat_norm.append(d / np.linalg.norm(v1))
        dup_stats.append({
            "pair": label,
            "diff_pct": rel * 100.0,
            "diff_snr_dB": snr_pair,
            "est_single_frame_snr_dB": snr_single,
            "norm_drift_pct": drift_signed,
            "current_diff_pct": i_rel,
        })
        print(f"  {label:24s}: ||dV||/||V||={rel*100:.4f}% (pair={snr_pair:.2f} dB, single={snr_single:.2f} dB), norm_drift={drift_signed:+.4f}%, I_diff={i_rel:.4f}%")

    # Inter-channel correlation across the 9 duplicate residual vectors (2048 ch)
    R_raw = np.vstack(res_mat_norm)  # (9, 2048)
    # Use a 64-ch even-subsampled view and per-row channel correlations to avoid huge 2048x2048 blowup
    # Actually 2048x2048 is only 32 MB — exact full correlation is instant!
    # Also check correlation across the 9 pairs (9x9) AND across excitation rows (64x64)
    row_res = np.stack([((k5_cache[f2][0] - k5_cache[f1][0]) / np.linalg.norm(k5_cache[f1][0])).mean(axis=1) for _, f1, f2 in dup_pairs], axis=0)  # (9, 64)
    # Signed drift vs random: check correlation between V2-V1 and V1!
    cos_with_v = [float(np.dot(k5_cache[f2][0].ravel() - k5_cache[f1][0].ravel(), k5_cache[f1][0].ravel()) /
                        (np.linalg.norm(k5_cache[f2][0].ravel() - k5_cache[f1][0].ravel()) * np.linalg.norm(k5_cache[f1][0].ravel())))
                  for _, f1, f2 in dup_pairs]
    # Channel-pair mean_r across the 9 repeat vectors (exclude zero-variance channels)
    stds = R_raw.std(axis=0)
    keep = stds > 1e-12
    # Mean Pearson r across 64 excitation-row means (so white-noise expectation is sqrt(2/pi/(9-2)) ~ 0.301)
    # Better: compute exact cross-pair cosine similarity of residual patterns!
    R_unit = R_raw / np.maximum(np.linalg.norm(R_raw, axis=1, keepdims=True), 1e-30)
    G_pair = R_unit @ R_unit.T
    iu_p = np.triu_indices(len(dup_pairs), k=1)
    mean_pair_cos = float(np.mean(G_pair[iu_p]))
    mean_abs_pair_cos = float(np.mean(np.abs(G_pair[iu_p])))
    # Also inter-channel mean_r on subsampled 128 channels (matching 19934632 104-ch scale)
    idx_sub = np.linspace(0, R_raw.shape[1] - 1, 128, dtype=int)
    R_sub = R_raw[:, idx_sub]
    C_sub = np.corrcoef(R_sub, rowvar=False)
    C_sub = np.nan_to_num(C_sub, nan=0.0)
    iu_c = np.triu_indices(C_sub.shape[0], k=1)
    mean_ch_r = float(np.mean(C_sub[iu_c]))
    mean_abs_ch_r = float(np.mean(np.abs(C_sub[iu_c])))
    # Expected E[|r|] for white Gaussian noise with n=9 samples
    rng = np.random.default_rng(42)
    wn = rng.standard_normal((len(dup_pairs), 128))
    Cw = np.corrcoef(wn, rowvar=False)
    wn_mean_abs_r = float(np.mean(np.abs(Cw[iu_c])))
    wn_mean_r = float(np.mean(Cw[iu_c]))
    print(f"KIT5 duplicate residual structure (n=9 pairs): mean_cos_with_V={np.mean(cos_with_v):+.3f} (range {np.min(cos_with_v):+.3f}..{np.max(cos_with_v):+.3f})")
    print(f"  cross-pair residual cos: mean={mean_pair_cos:+.3f}, mean|cos|={mean_abs_pair_cos:.3f}")
    print(f"  128-ch inter-channel Pearson r: mean_r={mean_ch_r:+.3f}, mean|r|={mean_abs_ch_r:.3f} (white-noise n=9: mean_r={wn_mean_r:+.3f}, mean|r|={wn_mean_abs_r:.3f})")

    # Now populate Exp A rows for KIT5
    for cond, skull, r_files, t_files in k5_cases:
        Vr = np.mean([k5_cache[f][0] for f in r_files], axis=0)
        Ir = np.mean([k5_cache[f][1] for f in r_files], axis=0)
        Vt = np.mean([k5_cache[f][0] for f in t_files], axis=0)
        It = np.mean([k5_cache[f][1] for f in t_files], axis=0)
        rep_diff = np.nan
        rep_snr = np.nan
        if len(r_files) == 2:
            v1r = k5_cache[r_files[0]][0].ravel()
            v2r = k5_cache[r_files[1]][0].ravel()
            rep_diff = float(np.linalg.norm(v2r - v1r) / np.linalg.norm(v1r)) * 100.0
            rep_snr = float(-20.0 * np.log10(max(rep_diff / 100.0, 1e-15)))
        for pat_name, rlist in k5_patterns.items():
            vr_p = Vr[rlist].ravel()
            vt_p = Vt[rlist].ravel()
            vmn, vmx, drr = adc_dr_db(vr_p)
            _, _, drt = adc_dr_db(vt_p)
            rs = float(np.linalg.norm(vt_p - vr_p) / np.linalg.norm(vr_p)) * 100.0
            rec_r = compute_reciprocity_4wire(Vr, Ir, rlist)
            rec_t = compute_reciprocity_4wire(Vt, It, rlist)
            rows_out.append({
                "tank": "KIT5_HeadPhantom",
                "n_el": 32,
                "freq_khz": "UNKNOWN",
                "modality": "SINGLE_FREQ_REAL_MAG_OR_INPHASE",
                "condition": cond,
                "skull": skull,
                "pattern": pat_name,
                "n_ch": int(vr_p.size),
                "I_pk_mA": float(np.max(np.abs(Ir[rlist]))),
                "min_abs_V_ref": vmn,
                "max_abs_V_ref": vmx,
                "adc_dr_ref_dB": drr,
                "adc_dr_tgt_dB": drt,
                "nan_inf_zero_ref": int(np.isnan(vr_p).sum() + np.isinf(vr_p).sum() + (vr_p == 0).sum()),
                "nan_inf_zero_tgt": int(np.isnan(vt_p).sum() + np.isinf(vt_p).sum() + (vt_p == 0).sum()),
                "rel_shift_pct": rs,
                "snr_0db_equiv_dB": float(-20.0 * np.log10(max(rs / 100.0, 1e-15))),
                "repeat_diff_pct": rep_diff if pat_name == "full_2048" else (
                    float(np.linalg.norm((k5_cache[r_files[1]][0][rlist] - k5_cache[r_files[0]][0][rlist]).ravel()) /
                          np.linalg.norm(k5_cache[r_files[0]][0][rlist].ravel())) * 100.0 if len(r_files) == 2 else np.nan
                ),
                "repeat_snr_dB": (
                    float(-20.0 * np.log10(max(
                        float(np.linalg.norm((k5_cache[r_files[1]][0][rlist] - k5_cache[r_files[0]][0][rlist]).ravel()) /
                              np.linalg.norm(k5_cache[r_files[0]][0][rlist].ravel())), 1e-15
                    ))) if len(r_files) == 2 else np.nan
                ),
                "repeat_mean_abs_corr": mean_abs_ch_r if pat_name == "full_2048" else np.nan,
                "recip_n_pairs": rec_r["n_pairs"],
                "recip_ref_med_pct": rec_r["med_rel_pct"],
                "recip_ref_p95_pct": rec_r["p95_rel_pct"],
                "recip_ref_max_pct": rec_r["max_rel_pct"],
                "recip_ref_med_ohm": rec_r["med_abs_ohm"],
                "recip_tgt_med_pct": rec_t["med_rel_pct"],
            })

    # Write CSV
    csv_path = RES_DIR / "expA_kit4_kit5_measurement_audit.csv"
    fieldnames = list(rows_out[0].keys())
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    # Save summary JSON for Exp A
    summary = {
        "kit4_units": u4,
        "kit4_freq_khz": "UNKNOWN",
        "kit5_freq_khz": "UNKNOWN",
        "kit5_3o20_minus_3o30_l2": diff_20_30,
        "kit5_repeat_pairs": dup_stats,
        "kit5_repeat_residual_corr": {
            "n_pairs": len(dup_pairs),
            "mean_cos_with_V": float(np.mean(cos_with_v)),
            "range_cos_with_V": [float(np.min(cos_with_v)), float(np.max(cos_with_v))],
            "cross_pair_mean_cos": mean_pair_cos,
            "cross_pair_mean_abs_cos": mean_abs_pair_cos,
            "ch128_mean_r": mean_ch_r,
            "ch128_mean_abs_r": mean_abs_ch_r,
            "white_noise_n9_mean_r": wn_mean_r,
            "white_noise_n9_mean_abs_r": wn_mean_abs_r,
        },
        "benchmarks_comparison": {
            "18407993_breast_phantom_repeat_snr_dB": 43.31,
            "19934632_tissue_r24_raw_snr_dB_med": 29.48,
            "19934632_tissue_detrend_z_snr_dB_med": 38.43,
            "19934632_mean_r_10k_100k": [0.740, 0.830],
            "target_4B_G2a_opp8_30mm_K64_plus10dB": [64.55, 74.80],
        },
    }
    (RES_DIR / "expA_summary.json").write_text(json.dumps(summary, indent=2))

    # Print concise summary table
    print(f"\nSaved {len(rows_out)} rows to {csv_path}")
    print("\n=== KIT4 MEASUREMENT SUMMARY ===")
    for r in rows_out:
        if r["tank"] == "KIT4_AgarCylinder":
            print(f"  {r['pattern']:26s} ch={r['n_ch']:4d} DR={r['adc_dr_ref_dB']:5.2f} dB shift={r['rel_shift_pct']:6.3f}% recip_med={r['recip_ref_med_pct']:5.2f}%")

    print("\n=== KIT5 FULL_2048 & PATTERN HIGHLIGHTS (Front_Skull & Middle_Skull) ===")
    for r in rows_out:
        if r["tank"] == "KIT5_HeadPhantom" and (
            r["pattern"] == "full_2048" or r["condition"] in ("Front_SmallInc", "Front_LargeInc") and r["skull"] == "Skull"
        ):
            rep_s = f"{r['repeat_snr_dB']:.2f} dB" if np.isfinite(r["repeat_snr_dB"]) else "N/A"
            print(f"  {r['skull']:7s} {r['condition']:16s} {r['pattern']:22s} DR={r['adc_dr_ref_dB']:5.2f} dB shift={r['rel_shift_pct']:6.3f}% repSNR={rep_s:>8s} recip_med={r['recip_ref_med_pct']:5.2f}%")


if __name__ == "__main__":
    main()
