#!/usr/bin/env python3
"""Step 1 — Exp A: Complex 1/500 kHz signal, mismatch, noise.pkl, run-jump & 4-wire reciprocity audit
on Zenodo 14833292 (potato_target.pkl, v0.pkl, noise.pkl).

Reads ONLY the compact verified .npz cache inside gitignored lit_cache/14833292/ plus src.protocols.
Zero repo mutations, zero guessed formulas.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_DIR))

from src.protocols import build_protocol_pairs

OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_nolte_fdeit_val"
CACHE_NPZ = OUT_DIR / "lit_cache/14833292/nolte_potato_compact.npz"
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def circular_stats_deg(angles_rad: np.ndarray) -> Dict[str, float]:
    """Circular median (wrapped around circular mean) and IQR/p10/p90 in degrees."""
    z = np.exp(1j * angles_rad.ravel())
    cmean = float(np.angle(np.mean(z)))
    R_bar = float(np.abs(np.mean(z)))
    # Wrap relative to circular mean
    rel = np.degrees(np.angle(np.exp(1j * (angles_rad.ravel() - cmean))))
    med = ((np.degrees(cmean) + float(np.median(rel)) + 180.0) % 360.0) - 180.0
    p10, p25, p75, p90 = np.percentile(rel, [10, 25, 75, 90])
    return {
        "circ_mean_deg": float(np.degrees(cmean)),
        "circ_med_deg": float(med),
        "R_bar": R_bar,
        "iqr_deg": float(p75 - p25),
        "p10_rel_deg": float(p10),
        "p90_rel_deg": float(p90),
    }


def find_adj_reciprocal_pairs(pairs: np.ndarray) -> List[Tuple[int, int, float]]:
    """Find exact reciprocal channel pairs (a,b,c,d) <-> (c,d,a,b) in (M, 4) adj_d1 table."""
    lookup: Dict[Tuple[int, int, int, int], Tuple[int, float]] = {}
    for idx, (a, b, c, d) in enumerate(pairs):
        ai, bi, ci, di = int(a), int(b), int(c), int(d)
        lookup[(ai, bi, ci, di)] = (idx, +1.0)
        lookup[(bi, ai, ci, di)] = (idx, -1.0)
        lookup[(ai, bi, di, ci)] = (idx, -1.0)
        lookup[(bi, ai, di, ci)] = (idx, +1.0)
    seen = set()
    rec = []
    for i, (a, b, c, d) in enumerate(pairs):
        key = (int(c), int(d), int(a), int(b))
        if key in lookup:
            j, sgn = lookup[key]
            pair_id = (min(i, j), max(i, j))
            if i != j and pair_id not in seen:
                seen.add(pair_id)
                rec.append((i, j, sgn))
    return rec


def mean_offdiag_corr(X: np.ndarray) -> Dict[str, float]:
    """Compute mean signed Pearson r, mean |r|, and theoretical white-noise E[|r|]."""
    # Filter zero-variance columns
    sd = np.std(X, axis=0)
    keep = sd > 1e-18
    Xk = X[:, keep]
    C = np.corrcoef(Xk, rowvar=False)
    n_c = C.shape[0]
    iu = np.triu_indices(n_c, k=1)
    vals = C[iu]
    # Finite-sample E[|r|] for i.i.d. Gaussian samples of length N: sqrt(2/(pi*(N-1))) approx
    n_s = X.shape[0]
    from math import exp, lgamma, log, pi
    e_abs_r = float(exp(lgamma((n_s - 1) / 2.0) - 0.5 * log(pi) - lgamma(n_s / 2.0))) if n_s > 2 else np.nan
    return {
        "n_samples": int(n_s),
        "n_channels": int(n_c),
        "mean_r": float(np.mean(vals)),
        "mean_abs_r": float(np.mean(np.abs(vals))),
        "p90_abs_r": float(np.percentile(np.abs(vals), 90)),
        "white_expected_abs_r": e_abs_r,
    }


def main() -> None:
    t0 = time.perf_counter()
    data = np.load(CACHE_NPZ)
    v0 = data["v0"].astype(np.float64)
    noise = data["noise"].astype(np.complex128)
    V1 = data["V1"].astype(np.complex128)
    V500 = data["V500"].astype(np.complex128)
    Vdiff = data["Vdiff"].astype(np.complex128)
    inv_pos = data["inv_pos"]
    n_rows, M = V1.shape
    n_u = int(len(np.unique(inv_pos)))
    n_runs = n_rows // n_u

    pairs = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    rec_pairs = find_adj_reciprocal_pairs(pairs)
    print(f"Loaded compact cache: V1={V1.shape}, noise={noise.shape}, reciprocal_pairs={len(rec_pairs)}")

    rows_csv: List[Dict] = []

    def add_row(section: str, metric: str, **kw) -> None:
        r = {"section": section, "metric": metric}
        r.update(kw)
        rows_csv.append(r)

    # 1. Per-frequency stats & empirical bipolar ADC DR (dB)
    for label, A in [("v0_mag_1khz", v0[None, :]), ("noise_1khz", noise), ("potato_1khz", V1), ("potato_500khz", V500), ("potato_voltage_diff", Vdiff)]:
        mag = np.abs(A)
        mx_all, mn_all = float(np.max(mag)), float(np.min(mag))
        # Per-frame median DR as well
        dr_per_frame = 20.0 * np.log10(np.max(mag, axis=1) / np.maximum(np.min(mag, axis=1), 1e-30))
        dr_all = 20.0 * np.log10(mx_all / max(mn_all, 1e-30))
        im_re = float(np.linalg.norm(np.imag(A)) / max(np.linalg.norm(np.real(A)), 1e-30)) if np.iscomplexobj(A) else 0.0
        n_nan = int(np.isnan(np.real(A)).sum() + (np.isnan(np.imag(A)).sum() if np.iscomplexobj(A) else 0))
        n_inf = int(np.isinf(np.real(A)).sum() + (np.isinf(np.imag(A)).sum() if np.iscomplexobj(A) else 0))
        n_zero = int((mag == 0.0).sum())
        add_row(
            "per_freq_signal", label,
            n_frames=int(A.shape[0]), n_ch=int(A.shape[1]),
            dtype=str(A.dtype), min_mag=mn_all, max_mag=mx_all, med_mag=float(np.median(mag)),
            dr_global_db=dr_all, dr_frame_med_db=float(np.median(dr_per_frame)),
            dr_frame_p10_db=float(np.percentile(dr_per_frame, 10)),
            dr_frame_p90_db=float(np.percentile(dr_per_frame, 90)),
            imag_over_real_norm=im_re, nan_count=n_nan, inf_count=n_inf, zero_count=n_zero,
        )
        print(f"  [{label:20s}] min={mn_all:.3e} max={mx_all:.3e} DR_med={np.median(dr_per_frame):.2f} dB (global {dr_all:.2f} dB) Im/Re={im_re:.4f}")

    # 2. Explicit voltage_diff hypothesis checks
    raw_fd = V500 - V1
    hypotheses = {
        "V500_minus_V1": raw_fd,
        "V500_div_V1": V500 / V1,
        "V1_div_V500": V1 / V500,
        "neg_V1_div_V500": -V1 / V500,
        "V1_minus_V500_div_V500": (V1 - V500) / V500,
        "V500_minus_V1_div_V500": (V500 - V1) / V500,
        "V500_div_V1_minus_1": (V500 - V1) / V1,
        "absV500_minus_absV1": np.abs(V500) - np.abs(V1),
        "V500_minus_V1_div_absV1": (V500 - V1) / np.abs(V1),
        "V1_minus_V500_div_V1": (V1 - V500) / V1,
    }
    print("\n--- voltage_diff hypothesis checks ---")
    vd_checks = {}
    for hname, H in hypotheses.items():
        rel_err = float(np.median(np.linalg.norm(Vdiff - H, axis=1) / np.maximum(np.linalg.norm(H, axis=1), 1e-30)))
        rel_err_vs_vd = float(np.median(np.linalg.norm(Vdiff - H, axis=1) / np.maximum(np.linalg.norm(Vdiff, axis=1), 1e-30)))
        corr_r = float(np.median([np.corrcoef(np.real(Vdiff[i]), np.real(H[i]))[0, 1] for i in range(0, n_rows, 200)]))
        corr_i = float(np.median([np.corrcoef(np.imag(Vdiff[i]), np.imag(H[i]))[0, 1] for i in range(0, n_rows, 200)])) if np.iscomplexobj(H) else 0.0
        corr_m = float(np.median([np.corrcoef(np.abs(Vdiff[i]), np.abs(H[i]))[0, 1] for i in range(0, n_rows, 200)]))
        vd_checks[hname] = {"rel_err_vs_H": rel_err, "rel_err_vs_vd": rel_err_vs_vd, "corr_real": corr_r, "corr_imag": corr_i, "corr_mag": corr_m}
        add_row("voltage_diff_check", hname, rel_err=rel_err, extra_val=corr_m, note=f"rel_vs_vd={rel_err_vs_vd:.4e}, corr_re={corr_r:.4f}, corr_im={corr_i:.4f}")
        print(f"  vs {hname:24s}: rel_err={rel_err:.5f} (vs_vd={rel_err_vs_vd:.5f}) corr_re={corr_r:.4f} corr_im={corr_i:.4f} corr_mag={corr_m:.4f}")

    # 3. Inter-frequency hardware mismatch (V500 / V1) across ALL rows & per-channel medians
    ratio_all = V500 / V1
    gain_all = np.abs(ratio_all)
    phase_all = np.angle(ratio_all)  # rad, in (-pi, pi]
    cstats_all = circular_stats_deg(phase_all)
    g_p = np.percentile(gain_all, [0, 5, 10, 25, 50, 75, 90, 95, 100])
    # Per-channel median across Run 0..5 vs Run 6..10
    r05 = slice(0, 6 * n_u)
    r610 = slice(6 * n_u, n_rows)
    ch_gain_all = np.median(gain_all, axis=0)
    ch_phase_all = np.angle(np.mean(np.exp(1j * phase_all), axis=0))
    ch_ratio_05 = np.median(np.real(V500[r05]), axis=0) + 1j * np.median(np.imag(V500[r05]), axis=0)
    ch_v1_05 = np.median(np.real(V1[r05]), axis=0) + 1j * np.median(np.imag(V1[r05]), axis=0)
    ch_ratio_610 = np.median(np.real(V500[r610]), axis=0) + 1j * np.median(np.imag(V500[r610]), axis=0)
    ch_v1_610 = np.median(np.real(V1[r610]), axis=0) + 1j * np.median(np.imag(V1[r610]), axis=0)
    ci_05 = ch_ratio_05 / ch_v1_05
    ci_610 = ch_ratio_610 / ch_v1_610
    ci_drift_rel = np.abs(ci_610 - ci_05) / np.abs(ci_05)
    ci_gain_shift_pct = 100.0 * (np.abs(ci_610) / np.abs(ci_05) - 1.0)
    ci_phase_shift_deg = np.degrees(np.angle(ci_610 / ci_05))

    print("\n--- Inter-frequency mismatch |V500|/|V1| & angle(V500/V1) ---")
    print(f"  gain min={g_p[0]:.4f}, p10={g_p[2]:.4f}, med={g_p[4]:.4f}, p90={g_p[6]:.4f}, max={g_p[8]:.4f}")
    print(f"  phase circ_mean={cstats_all['circ_mean_deg']:.2f} deg, circ_med={cstats_all['circ_med_deg']:.2f} deg, "
          f"R_bar={cstats_all['R_bar']:.4f}, IQR={cstats_all['iqr_deg']:.2f} deg, "
          f"p10..p90_rel=[{cstats_all['p10_rel_deg']:.2f}, {cstats_all['p90_rel_deg']:.2f}] deg")
    print(f"  Run 0-5 -> 6-10 c_i shift: med|dc|/c={100*np.median(ci_drift_rel):.3f}% "
          f"(max {100*np.max(ci_drift_rel):.3f}%), gain med={np.median(ci_gain_shift_pct):+.3f}%, "
          f"phase med={np.median(ci_phase_shift_deg):+.3f} deg")
    add_row(
        "hw_mismatch", "V500_over_V1_all_rows",
        min_mag=float(g_p[0]), max_mag=float(g_p[8]), med_mag=float(g_p[4]),
        extra_val=cstats_all["circ_med_deg"],
        note=f"p10_p90_gain=[{g_p[2]:.4f},{g_p[6]:.4f}]; circ_mean={cstats_all['circ_mean_deg']:.2f}deg; IQR={cstats_all['iqr_deg']:.2f}deg; R_bar={cstats_all['R_bar']:.4f}",
    )
    add_row(
        "hw_mismatch", "ci_drift_run0_5_to_6_10",
        med_mag=float(np.median(ci_drift_rel)), max_mag=float(np.max(ci_drift_rel)),
        extra_val=float(np.median(ci_phase_shift_deg)),
        note=f"gain_shift_med_pct={np.median(ci_gain_shift_pct):+.3f}%; phase_shift_iqr_deg={np.percentile(ci_phase_shift_deg,75)-np.percentile(ci_phase_shift_deg,25):.3f}",
    )

    # 4. Run-to-run stability & within-position CV (1 kHz & 500 kHz)
    V1_r = V1.reshape(n_runs, n_u, M)
    V5_r = V500.reshape(n_runs, n_u, M)
    # Within-position CV across all 11 runs, across runs 0..5, and across runs 6..10
    def within_cv_pct(A_3d: np.ndarray) -> Tuple[float, float, float]:
        # Complex RMS deviation / ||mean|| per position
        mu = np.mean(A_3d, axis=0, keepdims=True)
        res = A_3d - mu
        rms = np.sqrt(np.mean(np.sum(np.abs(res) ** 2, axis=2), axis=0))
        mu_n = np.linalg.norm(mu[0], axis=1)
        cv = 100.0 * rms / np.maximum(mu_n, 1e-30)
        return float(np.median(cv)), float(np.percentile(cv, 10)), float(np.percentile(cv, 90))

    cv1_all = within_cv_pct(V1_r)
    cv1_05 = within_cv_pct(V1_r[:6])
    cv1_610 = within_cv_pct(V1_r[6:])
    cv5_all = within_cv_pct(V5_r)
    cv5_05 = within_cv_pct(V5_r[:6])
    cv5_610 = within_cv_pct(V5_r[6:])
    # Exact run 5 -> 6 step jump (median across 1247 positions)
    jump1_pct = 100.0 * (np.linalg.norm(V1_r[6], axis=1) / np.linalg.norm(V1_r[5], axis=1) - 1.0)
    jump5_pct = 100.0 * (np.linalg.norm(V5_r[6], axis=1) / np.linalg.norm(V5_r[5], axis=1) - 1.0)
    # Per-channel jump complex norm diff
    j1_vec = 100.0 * np.median(np.linalg.norm(V1_r[6] - V1_r[5], axis=1) / np.linalg.norm(V1_r[5], axis=1))
    j5_vec = 100.0 * np.median(np.linalg.norm(V5_r[6] - V5_r[5], axis=1) / np.linalg.norm(V5_r[5], axis=1))
    # Compute potato fdEIT raw residual CV (after removing run0..5 c_i)
    fd_c_all = (V500 - ci_05[None, :] * V1).reshape(n_runs, n_u, M)
    # Wait: normalize by ||V500|| so CV is relative to V500 (same denominator across methods)
    res_fd_05 = fd_c_all[:6] - np.mean(fd_c_all[:6], axis=0, keepdims=True)
    rms_fd_05 = np.sqrt(np.mean(np.sum(np.abs(res_fd_05) ** 2, axis=2), axis=0))
    v5_norm_pos = np.linalg.norm(np.mean(V5_r[:6], axis=0), axis=1)
    cv_fdc_vs_v5_05 = 100.0 * float(np.median(rms_fd_05 / v5_norm_pos))
    res_fd_all = fd_c_all - np.mean(fd_c_all, axis=0, keepdims=True)
    rms_fd_all = np.sqrt(np.mean(np.sum(np.abs(res_fd_all) ** 2, axis=2), axis=0))
    cv_fdc_vs_v5_all = 100.0 * float(np.median(rms_fd_all / v5_norm_pos))

    print("\n--- Run stability & repeat CV (%) ---")
    print(f"  1 kHz within-pos CV: all11={cv1_all[0]:.3f}% [p10={cv1_all[1]:.3f}, p90={cv1_all[2]:.3f}] | r0-5={cv1_05[0]:.3f}% | r6-10={cv1_610[0]:.3f}%")
    print(f"  500kHz within-pos CV: all11={cv5_all[0]:.3f}% [p10={cv5_all[1]:.3f}, p90={cv5_all[2]:.3f}] | r0-5={cv5_05[0]:.3f}% | r6-10={cv5_610[0]:.3f}%")
    print(f"  Run 5->6 norm jump: V1={np.median(jump1_pct):+.3f}% (vec {j1_vec:.3f}%), V500={np.median(jump5_pct):+.3f}% (vec {j5_vec:.3f}%)")
    print(f"  fdC residual RMS/||V500||: r0-5={cv_fdc_vs_v5_05:.3f}% ({-20*np.log10(cv_fdc_vs_v5_05/100):.2f} dB), all11={cv_fdc_vs_v5_all:.3f}% ({-20*np.log10(cv_fdc_vs_v5_all/100):.2f} dB)")
    add_row("run_stability", "V1_within_pos_cv_pct", med_mag=cv1_all[0], note=f"r0_5={cv1_05[0]:.3f}%; r6_10={cv1_610[0]:.3f}%; run5to6_norm={np.median(jump1_pct):+.3f}%; vec={j1_vec:.3f}%")
    add_row("run_stability", "V500_within_pos_cv_pct", med_mag=cv5_all[0], note=f"r0_5={cv5_05[0]:.3f}%; r6_10={cv5_610[0]:.3f}%; run5to6_norm={np.median(jump5_pct):+.3f}%; vec={j5_vec:.3f}%")
    add_row("run_stability", "fdC_repeat_rms_over_V500_pct", med_mag=cv_fdc_vs_v5_all, extra_val=cv_fdc_vs_v5_05, note=f"snr_r0_5_db={-20*np.log10(cv_fdc_vs_v5_05/100):.2f}; snr_all11_db={-20*np.log10(cv_fdc_vs_v5_all/100):.2f}")

    # Run-by-run norms (for plotting)
    run_norms_v1 = [float(np.median(np.linalg.norm(V1_r[r], axis=1))) for r in range(n_runs)]
    run_norms_v5 = [float(np.median(np.linalg.norm(V5_r[r], axis=1))) for r in range(n_runs)]

    # 5. noise.pkl (1 kHz, n=100) audit — SNR, CV, correlation, v0 vs mean(noise)
    mu_n_cplx = np.mean(noise, axis=0)
    mu_n_mag = np.mean(np.abs(noise), axis=0)
    res_n_cplx = noise - mu_n_cplx[None, :]
    res_n_mag = np.abs(noise) - mu_n_mag[None, :]
    # Per-frame relative error (single-frame SNR) & pair-diff SNR (consecutive pairs)
    rel_n_cplx = np.linalg.norm(res_n_cplx, axis=1) / np.linalg.norm(mu_n_cplx)
    rel_n_mag = np.linalg.norm(res_n_mag, axis=1) / np.linalg.norm(mu_n_mag)
    rel_n_vs_v0 = np.linalg.norm(np.abs(noise) - v0[None, :], axis=1) / np.linalg.norm(v0)
    pair_cplx = np.linalg.norm(noise[1::2] - noise[0::2], axis=1) / np.linalg.norm(mu_n_cplx)
    pair_mag = np.linalg.norm(np.abs(noise[1::2]) - np.abs(noise[0::2]), axis=1) / np.linalg.norm(mu_n_mag)
    # Per-channel CV (%)
    ch_cv_cplx = 100.0 * np.sqrt(np.mean(np.abs(res_n_cplx) ** 2, axis=0)) / np.abs(mu_n_cplx)
    ch_cv_mag = 100.0 * np.std(np.abs(noise), axis=0) / mu_n_mag
    # Baseline drift v0 vs mean(|noise|) and |mean(noise)|
    v0_vs_mean_abs_n = float(np.linalg.norm(mu_n_mag - v0) / np.linalg.norm(v0))
    v0_vs_abs_mean_n = float(np.linalg.norm(np.abs(mu_n_cplx) - v0) / np.linalg.norm(v0))
    # Inter-channel residual correlation (real-stacked complex, real part, imag part, mag)
    corr_n_re = mean_offdiag_corr(np.real(res_n_cplx))
    corr_n_im = mean_offdiag_corr(np.imag(res_n_cplx))
    corr_n_mag = mean_offdiag_corr(res_n_mag)
    # Also print run-by-run jump profile and voltage_diff ratio diagnostics
    print("\n--- Run-to-run step jumps (vec % vs prev run) ---")
    r2r_jumps = []
    for r in range(1, n_runs):
        j1 = 100.0 * float(np.median(np.linalg.norm(V1_r[r] - V1_r[r - 1], axis=1) / np.linalg.norm(V1_r[r - 1], axis=1)))
        j5 = 100.0 * float(np.median(np.linalg.norm(V5_r[r] - V5_r[r - 1], axis=1) / np.linalg.norm(V5_r[r - 1], axis=1)))
        r2r_jumps.append({"from_run": r - 1, "to_run": r, "V1_vec_jump_pct": j1, "V500_vec_jump_pct": j5})
        print(f"  run {r-1:2d}->{r:2d}: V1={j1:.3f}%  V500={j5:.3f}%")
    # Also check ratio Vdiff / (V1/V500) to see exact formula!
    rat_vd_v1v5 = Vdiff / (V1 / V500)
    print(f"  Vdiff / (V1/V500) sample[0,:5]: {np.round(rat_vd_v1v5[0, :5], 4).tolist()}")
    print(f"  (Vdiff + 1) * V500 / V1 sample[0,:5]: {np.round((Vdiff[0, :5] + 1.0) * V500[0, :5] / V1[0, :5], 4).tolist()}")
    max_vd_exact = float(np.max(np.abs(Vdiff - (V1 - V500) / V500)))
    print(f"  MAX |voltage_diff - (V1 - V500)/V500| across all 13717x208 = {max_vd_exact:.3e}")

    # Also check potato 1 kHz & 500 kHz repeat residual correlation (Runs 0..5 for pos 0..1246 mean-sub -> 6*1247 -> wait: sample 100 pos or run-mean-centered!)
    # Use per-position residuals across runs 0..5 for a clean 100-sample-equivalent temporal drift check
    res_p1_r05 = (V1_r[:6] - np.mean(V1_r[:6], axis=0, keepdims=True)).reshape(-1, M)
    res_p5_r05 = (V5_r[:6] - np.mean(V5_r[:6], axis=0, keepdims=True)).reshape(-1, M)
    corr_p1_re = mean_offdiag_corr(np.real(res_p1_r05))
    corr_p5_re = mean_offdiag_corr(np.real(res_p5_r05))
    # Cosine similarity of noise residual with mean(noise) (common-mode gain drift check!)
    cos_n_gain = [float(np.real(np.vdot(res_n_cplx[i], mu_n_cplx)) / (np.linalg.norm(res_n_cplx[i]) * np.linalg.norm(mu_n_cplx))) for i in range(noise.shape[0])]
    # Temporal drift across noise frames 0..99
    n_norms = np.linalg.norm(noise, axis=1)
    t_idx = np.arange(noise.shape[0], dtype=np.float64)
    n_drift_r = float(np.corrcoef(t_idx, n_norms)[0, 1])

    snr_n_cplx_1f_rms = float(-20.0 * np.log10(np.sqrt(np.mean(rel_n_cplx ** 2))))
    snr_n_cplx_1f_med = float(-20.0 * np.log10(np.median(rel_n_cplx)))
    snr_n_mag_1f_med = float(-20.0 * np.log10(np.median(rel_n_mag)))
    snr_n_pair_cplx_med = float(-20.0 * np.log10(np.median(pair_cplx)))
    snr_n_pair_mag_med = float(-20.0 * np.log10(np.median(pair_mag)))
    snr_n_v0_mag_med = float(-20.0 * np.log10(np.median(rel_n_vs_v0)))

    print("\n--- noise.pkl (1 kHz, n=100; NO_500KHZ_EMPTY_TANK_NOISE) ---")
    print(f"  1f complex RMS rel={100*np.sqrt(np.mean(rel_n_cplx**2)):.3f}% ({snr_n_cplx_1f_rms:.2f} dB) | med={100*np.median(rel_n_cplx):.3f}% ({snr_n_cplx_1f_med:.2f} dB)")
    print(f"  1f mag vs mean(|n|): med={100*np.median(rel_n_mag):.3f}% ({snr_n_mag_1f_med:.2f} dB) | vs v0: med={100*np.median(rel_n_vs_v0):.3f}% ({snr_n_v0_mag_med:.2f} dB)")
    print(f"  pair-diff: cplx med={100*np.median(pair_cplx):.3f}% ({snr_n_pair_cplx_med:.2f} dB) | mag med={100*np.median(pair_mag):.3f}% ({snr_n_pair_mag_med:.2f} dB)")
    print(f"  v0 vs mean(|noise|)={100*v0_vs_mean_abs_n:.3f}%, vs |mean(noise)|={100*v0_vs_abs_mean_n:.3f}%")
    print(f"  noise ch CV%: cplx med={np.median(ch_cv_cplx):.3f}% [p10={np.percentile(ch_cv_cplx,10):.3f}, p90={np.percentile(ch_cv_cplx,90):.3f}] | mag med={np.median(ch_cv_mag):.3f}%")
    print(f"  corr(res): Re mean_r={corr_n_re['mean_r']:+.4f} (|r|={corr_n_re['mean_abs_r']:.4f} vs white {corr_n_re['white_expected_abs_r']:.4f}) | "
          f"Im mean_r={corr_n_im['mean_r']:+.4f} | Mag mean_r={corr_n_mag['mean_r']:+.4f} | "
          f"mean|cos(dV,V)|={np.mean(np.abs(cos_n_gain)):.4f} | norm_vs_idx_r={n_drift_r:+.4f}")
    print(f"  potato r0-5 res corr: V1_Re mean_r={corr_p1_re['mean_r']:+.4f} (|r|={corr_p1_re['mean_abs_r']:.4f} vs white {corr_p1_re['white_expected_abs_r']:.4f}) | "
          f"V500_Re mean_r={corr_p5_re['mean_r']:+.4f} (|r|={corr_p5_re['mean_abs_r']:.4f} vs white {corr_p5_re['white_expected_abs_r']:.4f})")

    add_row("noise_1khz", "single_frame_complex", med_mag=float(np.median(rel_n_cplx)), extra_val=snr_n_cplx_1f_med, note=f"rms_snr_db={snr_n_cplx_1f_rms:.2f}; NO_500KHZ_EMPTY_TANK_NOISE")
    add_row("noise_1khz", "single_frame_mag_vs_mean", med_mag=float(np.median(rel_n_mag)), extra_val=snr_n_mag_1f_med, note=f"vs_v0_med={np.median(rel_n_vs_v0):.5f} ({snr_n_v0_mag_med:.2f} dB)")
    add_row("noise_1khz", "pair_diff_complex_and_mag", med_mag=float(np.median(pair_cplx)), extra_val=snr_n_pair_cplx_med, note=f"mag_pair_snr_db={snr_n_pair_mag_med:.2f}")
    add_row("noise_1khz", "residual_corr_and_drift", extra_val=corr_n_re["mean_r"], note=f"Re_abs={corr_n_re['mean_abs_r']:.4f}, white_exp={corr_n_re['white_expected_abs_r']:.4f}, Im={corr_n_im['mean_r']:+.4f}, Mag={corr_n_mag['mean_r']:+.4f}, v0_vs_mean_abs={100*v0_vs_mean_abs_n:.3f}%, pot_V1_Re={corr_p1_re['mean_r']:+.4f}, pot_V500_Re={corr_p5_re['mean_r']:+.4f}")

    # 6. 4-wire reciprocity audit across the 104 reciprocal pairs in adj_d1 (208 directed ch)
    ii = np.array([p[0] for p in rec_pairs], dtype=int)
    jj = np.array([p[1] for p in rec_pairs], dtype=int)
    sg = np.array([p[2] for p in rec_pairs], dtype=np.float64)

    def recip_stats(name: str, A: np.ndarray) -> Dict:
        diff = A[:, ii] - sg[None, :] * A[:, jj]
        denom = 0.5 * (np.abs(A[:, ii]) + np.abs(A[:, jj]))
        rel_pct = 100.0 * np.abs(diff) / np.maximum(denom, 1e-30)
        mag_diff_pct = 100.0 * np.abs(np.abs(A[:, ii]) - np.abs(A[:, jj])) / np.maximum(denom, 1e-30)
        ph_diff = np.angle(A[:, ii] / (sg[None, :] * A[:, jj])) if np.iscomplexobj(A) else np.zeros_like(rel_pct)
        ph_abs_deg = np.abs(np.degrees(ph_diff))
        # Per-pair median across frames
        pp_med = np.median(rel_pct, axis=0)
        pp_mag = np.median(mag_diff_pct, axis=0)
        pp_ph = np.median(ph_abs_deg, axis=0)
        out = {
            "n_rec_pairs": int(len(rec_pairs)),
            "cplx_med_pct": float(np.median(pp_med)),
            "cplx_p90_pct": float(np.percentile(pp_med, 90)),
            "cplx_max_pct": float(np.max(pp_med)),
            "mag_med_pct": float(np.median(pp_mag)),
            "phase_abs_med_deg": float(np.median(pp_ph)),
            "phase_abs_p90_deg": float(np.percentile(pp_ph, 90)),
        }
        add_row(
            "reciprocity_4wire", name, n_ch=len(rec_pairs),
            med_mag=out["cplx_med_pct"], max_mag=out["cplx_max_pct"],
            extra_val=out["phase_abs_med_deg"],
            note=f"p90_cplx={out['cplx_p90_pct']:.3f}%; mag_med={out['mag_med_pct']:.3f}%; phase_p90={out['phase_abs_p90_deg']:.3f}deg",
        )
        print(f"  [recip {name:16s}] cplx med={out['cplx_med_pct']:.3f}% (p90={out['cplx_p90_pct']:.3f}%, max={out['cplx_max_pct']:.3f}%) | "
              f"mag med={out['mag_med_pct']:.3f}% | |dphase| med={out['phase_abs_med_deg']:.3f} deg (p90={out['phase_abs_p90_deg']:.3f})")
        return out

    print("\n--- 4-wire reciprocity across 104 adj_d1 pairs ---")
    rec_v0 = recip_stats("v0_mag_1khz", v0[None, :])
    rec_noise = recip_stats("noise_1khz", noise)
    rec_v1 = recip_stats("potato_1khz", V1)
    rec_v500 = recip_stats("potato_500khz", V500)
    # Check reciprocity of the mismatch factor c_i = V500/V1!
    rec_ci = recip_stats("mismatch_ci", ratio_all)

    # Save CSV
    csv_path = RES_DIR / "expA_nolte_complex_audit.csv"
    fieldnames = [
        "section", "metric", "n_frames", "n_ch", "dtype",
        "min_mag", "max_mag", "med_mag",
        "dr_global_db", "dr_frame_med_db", "dr_frame_p10_db", "dr_frame_p90_db",
        "imag_over_real_norm", "nan_count", "inf_count", "zero_count",
        "rel_err", "extra_val", "note",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_csv:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    # Also save compact JSON summary (incl. arrays needed for Exp A plot)
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "no_500khz_empty_tank_noise": True,
        "voltage_diff_checks": vd_checks,
        "hw_mismatch": {
            "gain_percentiles": {k: float(v) for k, v in zip(["min", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "max"], g_p)},
            "phase_stats_deg": cstats_all,
            "ch_gain_med": [float(x) for x in ch_gain_all],
            "ch_phase_med_deg": [float(np.degrees(x)) for x in ch_phase_all],
            "ci_drift_run0_5_to_6_10_med_pct": float(100.0 * np.median(ci_drift_rel)),
            "ci_drift_run0_5_to_6_10_max_pct": float(100.0 * np.max(ci_drift_rel)),
            "ci_gain_shift_med_pct": float(np.median(ci_gain_shift_pct)),
            "ci_phase_shift_med_deg": float(np.median(ci_phase_shift_deg)),
        },
        "run_stability": {
            "n_runs": int(n_runs),
            "n_unique_pos": int(n_u),
            "run_med_norm_V1": run_norms_v1,
            "run_med_norm_V500": run_norms_v5,
            "cv1_all11_p10_50_90_pct": list(cv1_all),
            "cv1_r0_5_pct": cv1_05[0],
            "cv1_r6_10_pct": cv1_610[0],
            "cv5_all11_p10_50_90_pct": list(cv5_all),
            "cv5_r0_5_pct": cv5_05[0],
            "cv5_r6_10_pct": cv5_610[0],
            "run5_to_6_norm_jump_V1_pct": float(np.median(jump1_pct)),
            "run5_to_6_norm_jump_V500_pct": float(np.median(jump5_pct)),
            "run5_to_6_vec_jump_V1_pct": float(j1_vec),
            "run5_to_6_vec_jump_V500_pct": float(j5_vec),
            "r2r_jumps": r2r_jumps,
            "fdC_rms_over_V500_r0_5_pct": cv_fdc_vs_v5_05,
            "fdC_rms_over_V500_all11_pct": cv_fdc_vs_v5_all,
            "fdC_snr_r0_5_db": float(-20.0 * np.log10(cv_fdc_vs_v5_05 / 100.0)),
            "fdC_snr_all11_db": float(-20.0 * np.log10(cv_fdc_vs_v5_all / 100.0)),
        },
        "noise_1khz": {
            "n_frames": int(noise.shape[0]),
            "snr_1f_cplx_rms_db": snr_n_cplx_1f_rms,
            "snr_1f_cplx_med_db": snr_n_cplx_1f_med,
            "snr_1f_mag_vs_mean_med_db": snr_n_mag_1f_med,
            "snr_1f_mag_vs_v0_med_db": snr_n_v0_mag_med,
            "snr_pair_cplx_med_db": snr_n_pair_cplx_med,
            "snr_pair_mag_med_db": snr_n_pair_mag_med,
            "v0_vs_mean_abs_noise_pct": 100.0 * v0_vs_mean_abs_n,
            "v0_vs_abs_mean_noise_pct": 100.0 * v0_vs_abs_mean_n,
            "ch_cv_cplx_med_pct": float(np.median(ch_cv_cplx)),
            "ch_cv_mag_med_pct": float(np.median(ch_cv_mag)),
            "corr_re": corr_n_re,
            "corr_im": corr_n_im,
            "corr_mag": corr_n_mag,
            "mean_abs_cos_dv_v": float(np.mean(np.abs(cos_n_gain))),
            "norm_drift_vs_idx_r": n_drift_r,
            "potato_r0_5_res_corr_V1_re": corr_p1_re,
            "potato_r0_5_res_corr_V500_re": corr_p5_re,
            "rel_err_frames_cplx_pct": [float(100.0 * x) for x in rel_n_cplx],
        },
        "reciprocity": {
            "v0_mag_1khz": rec_v0,
            "noise_1khz": rec_noise,
            "potato_1khz": rec_v1,
            "potato_500khz": rec_v500,
            "mismatch_ci": rec_ci,
        },
        "dr_summary_db": {
            "v0_1khz": float(20.0 * np.log10(np.max(v0) / np.min(v0))),
            "noise_1khz_med": float(np.median(20.0 * np.log10(np.max(np.abs(noise), axis=1) / np.min(np.abs(noise), axis=1)))),
            "potato_1khz_med": float(np.median(20.0 * np.log10(np.max(np.abs(V1), axis=1) / np.min(np.abs(V1), axis=1)))),
            "potato_500khz_med": float(np.median(20.0 * np.log10(np.max(np.abs(V500), axis=1) / np.min(np.abs(V500), axis=1)))),
        },
    }
    (RES_DIR / "expA_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {csv_path.name} and expA_summary.json in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
