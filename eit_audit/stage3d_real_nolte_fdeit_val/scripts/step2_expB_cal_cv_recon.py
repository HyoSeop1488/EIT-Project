#!/usr/bin/env python3
"""Step 2 — Exp B: Complex c_i calibration (fdW vs fdC), rank1_detrend / cm_remove,
complex vs mag-only GroupKFold & 4x4 spatial-block CV, and real complex fdEIT
reconstructions (Tikhonov, NOSER, Huber_IRLS_GN, TinyGN_grid96_k12 sharp vs damped).

Excludes potato_target.pkl['voltage_diff'] (verified == (V1 - V500)/V500 to 0.000e+00).
Uses promoted src.cem_2d, src.protocols, src.features, src.robust_pperp, and src.tinygn read-only.
SCOPE LABELS: SURROGATE_TANK_MESH_APPROX, ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL,
              DESKTOP_CPU_TIMING_ONLY, NON_CLINICAL_PHANTOM, NO_500KHZ_EMPTY_TANK_NOISE.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

REPO_DIR = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_DIR))

from src.cem_2d import CEMForward, build_disk_mesh, extract_voltages
from src.features import align_alpha_complex, calibrate_ci_complex, normalize_global_l2
from src.protocols import build_protocol_pairs
from src.robust_pperp import cm_remove, rank1_detrend
from src.tinygn import (
    DESKTOP_CPU_TIMING_TAG,
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    build_polar_grid_projector,
    build_weighted_tikh_svd,
    compress_projector_svd,
    eval_svd_int8_sim,
    gcv_and_lcurve,
    projector_from_svd,
)

SEED = 42
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_nolte_fdeit_val"
CACHE_NPZ = OUT_DIR / "lit_cache/14833292/nolte_potato_compact.npz"
RES_DIR = OUT_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def check_symmetry(A) -> float:
    diff = (A - A.T)
    return float(np.max(np.abs(diff.data)) / max(np.max(np.abs(A.data)), 1e-30)) if diff.nnz else 0.0


def ang_to_bin(ang_rad: np.ndarray, n_bins: int) -> np.ndarray:
    deg = np.mod(np.degrees(ang_rad), 360.0)
    return (np.floor(deg / (360.0 / n_bins)).astype(int)) % n_bins


def bin_acc_pm1(pred: np.ndarray, true: np.ndarray, n_bins: int) -> Tuple[float, float]:
    d = np.abs(pred - true)
    d = np.minimum(d, n_bins - d)
    return float(np.mean(d == 0)), float(np.mean(d <= 1))


def make_spatial_block_groups(x_norm: np.ndarray, y_norm: np.ndarray, n_grid: int = 4) -> np.ndarray:
    bx = np.clip(np.floor((x_norm + 1.0) / 2.0 * n_grid).astype(int), 0, n_grid - 1)
    by = np.clip(np.floor((y_norm + 1.0) / 2.0 * n_grid).astype(int), 0, n_grid - 1)
    return bx * n_grid + by


def greit_metrics(ds: np.ndarray, xy_m: np.ndarray, ref_xy_m: np.ndarray, R_m: float, sign: float = 1.0) -> Dict[str, float]:
    s = ds * sign
    mx = float(np.max(s))
    if mx <= 1e-18 or not np.isfinite(mx):
        return dict(pe_mm=np.nan, pe_r=np.nan, mae_deg=np.nan, sec8_ok=0.0, sec8_pm1=0.0, quad4_ok=0.0,
                    res=np.nan, ar=np.nan, sd=np.nan, pred_x=np.nan, pred_y=np.nan)
    mask = s >= 0.5 * mx
    w = s[mask] ** 2
    cen = (w[:, None] * xy_m[mask]).sum(axis=0) / w.sum()
    pe_m = float(np.linalg.norm(cen - ref_xy_m))
    pe_mm = pe_m * 1000.0
    pe_r = pe_m / R_m
    ap = float(np.arctan2(cen[1], cen[0]))
    at = float(np.arctan2(ref_xy_m[1], ref_xy_m[0]))
    mae = float(np.degrees(abs(np.angle(np.exp(1j * (ap - at))))))
    s8_p, s8_t = int(ang_to_bin(np.array([ap]), 8)[0]), int(ang_to_bin(np.array([at]), 8)[0])
    d8 = min(abs(s8_p - s8_t), 8 - abs(s8_p - s8_t))
    q4_p, q4_t = int(ang_to_bin(np.array([ap]), 4)[0]), int(ang_to_bin(np.array([at]), 4)[0])
    frac = float(np.mean(mask))
    res = float(np.sqrt(frac))
    ar = float(np.sum(np.maximum(s, 0.0)) / max(mx, 1e-18)) / len(s)
    radii = np.linalg.norm(xy_m[mask] - cen[None, :], axis=1)
    r_eq = float(np.percentile(np.linalg.norm(xy_m - cen[None, :], axis=1), 100.0 * frac))
    sd = float(np.mean(radii > r_eq))
    return dict(
        pe_mm=pe_mm, pe_r=pe_r, mae_deg=mae,
        sec8_ok=float(d8 == 0), sec8_pm1=float(d8 <= 1), quad4_ok=float(q4_p == q4_t),
        res=res, ar=ar, sd=sd, pred_x=float(cen[0]), pred_y=float(cen[1]),
    )


def huber_irls_gn_solve(
    J: np.ndarray,
    dv: np.ndarray,
    lam_rel: float,
    p: float = 0.50,
    k_huber: float = 1.345,
    n_iter: int = 15,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    M, _ = J.shape
    s_col = np.linalg.norm(J, axis=0)
    s_safe = np.where(s_col > 0.0, s_col, 1.0)
    col_sc = s_safe ** (-float(p))
    Jw = J * col_sc[None, :]
    tr_mean = float(np.sum(Jw * Jw) / M)
    lam = float(lam_rel) * tr_mean
    JJt = Jw @ Jw.T
    ds_w = Jw.T @ np.linalg.solve(JJt + lam * np.eye(M), dv)
    w = np.ones(M, dtype=np.float64)
    nf = 1e-6 * float(np.linalg.norm(dv)) / np.sqrt(max(M, 1))
    for _ in range(n_iter):
        r = dv - Jw @ ds_w
        mad = float(np.median(np.abs(r)))
        sc = max(1.4826 * mad, nf, 1e-18)
        dl = k_huber * sc
        ar = np.abs(r)
        wn = np.where(ar <= dl, 1.0, dl / np.maximum(ar, 1e-30))
        sw = np.sqrt(wn)
        Aw = (sw[:, None] * JJt) * sw[None, :]
        Aw.flat[:: M + 1] += lam
        yw = np.linalg.solve(Aw, sw * dv)
        ds_w = Jw.T @ (sw * yw)
        if float(np.max(np.abs(wn - w))) < tol:
            w = wn
            break
        w = wn
    return col_sc * ds_w, w, 1e3 * (time.perf_counter() - t0)


def eval_cv_ridge(
    V1: np.ndarray,
    V500: np.ndarray,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    groups: np.ndarray,
    mode: str,
    alpha_ridge: float = 10.0,
    drift_mit: str = "none",
) -> Dict[str, float]:
    """Strict leak-free GroupKFold Ridge(cos, sin) + Ridge(x, y) CV.

    All reference means (`v1_ref`, `v500_ref`), `alpha_cplx`, `c_i`, and `rank1_detrend`
    PCA axes are fit STRICTLY on `tr` fold only!
    """
    true_ang = np.arctan2(y_norm, x_norm)
    true_xy = np.column_stack([x_norm, y_norm])
    gkf = GroupKFold(n_splits=5)

    ang_errs, pe_rs, s8s, s8pm1s, q4s = [], [], [], [], []
    # Also track cross-block background residual metric (center/mean shift across folds)
    bg_shifts = []

    for tr, va in gkf.split(V1, groups=groups):
        r1 = np.mean(V1[tr], axis=0)
        r5 = np.mean(V500[tr], axis=0)

        def build_dv(A1: np.ndarray, A5: np.ndarray) -> np.ndarray:
            if mode == "td_1khz_cplx":
                return normalize_global_l2(A1, r1)
            if mode == "td_1khz_mag":
                return normalize_global_l2(np.abs(A1), np.abs(r1))
            if mode == "sf_500khz_cplx":
                return normalize_global_l2(A5, r5)
            if mode == "fd_raw_cplx":
                d = (A5 - A1) - (r5 - r1)[None, :]
                return d / np.linalg.norm(r5)
            if mode == "fd_raw_mag":
                m_tr = np.abs(r5) - np.abs(r1)
                d = (np.abs(A5) - np.abs(A1)) - m_tr[None, :]
                return d / np.linalg.norm(r5)
            if mode == "fdW_alpha_cplx":
                _, a_c = align_alpha_complex(r5, r1, normalize=False)
                d = (A5 - a_c * A1) - (r5 - a_c * r1)[None, :]
                return d / np.linalg.norm(r5)
            if mode == "fdW_mag":
                _, a_c = align_alpha_complex(r5, r1, normalize=False)
                d_tr = np.abs(r5 - a_c * r1)
                d = np.abs(A5 - a_c * A1) - d_tr[None, :]
                return d / np.linalg.norm(r5)
            if mode == "fdC_ci_cplx":
                out_c = calibrate_ci_complex(A1, A5, r1, r5)
                return out_c["ddv_fd_c_norm"]
            if mode == "fdC_ci_mag":
                out_c = calibrate_ci_complex(A1, A5, r1, r5)
                return np.abs(out_c["ddv_fd_c_norm"])
            raise ValueError(f"Unknown mode: {mode}")

        D_tr = build_dv(V1[tr], V500[tr])
        D_va = build_dv(V1[va], V500[va])

        # Track mean residual shift norm of val relative to train mean (background drift proxy)
        bg_shifts.append(float(np.linalg.norm(np.mean(D_va, axis=0))))

        if drift_mit == "cm_remove":
            D_tr = cm_remove(D_tr)
            D_va = cm_remove(D_va)
        elif drift_mit == "rank1_detrend":
            D_tr, u_ax = rank1_detrend(D_tr)
            D_va, _ = rank1_detrend(D_va, u_axis=u_ax)

        if np.iscomplexobj(D_tr):
            X_tr = np.hstack([np.real(D_tr), np.imag(D_tr)])
            X_va = np.hstack([np.real(D_va), np.imag(D_va)])
        else:
            X_tr = D_tr.astype(np.float64)
            X_va = D_va.astype(np.float64)

        # Standardize per fold
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        X_tr_s = (X_tr - mu) / sd
        X_va_s = (X_va - mu) / sd

        # Predict (cos, sin) and (x, y)
        y_cs_tr = np.column_stack([np.cos(true_ang[tr]), np.sin(true_ang[tr])])
        reg_cs = Ridge(alpha=alpha_ridge)
        reg_cs.fit(X_tr_s, y_cs_tr)
        p_cs = reg_cs.predict(X_va_s)
        pa = np.arctan2(p_cs[:, 1], p_cs[:, 0])
        err = np.degrees(np.abs(np.angle(np.exp(1j * (pa - true_ang[va])))))
        ang_errs.append(err)
        s8_p, s8_t = ang_to_bin(pa, 8), ang_to_bin(true_ang[va], 8)
        a0, a1 = bin_acc_pm1(s8_p, s8_t, 8)
        s8s.append(a0)
        s8pm1s.append(a1)
        q4_a, _ = bin_acc_pm1(ang_to_bin(pa, 4), ang_to_bin(true_ang[va], 4), 4)
        q4s.append(q4_a)

        reg_xy = Ridge(alpha=alpha_ridge)
        reg_xy.fit(X_tr_s, true_xy[tr])
        p_xy = reg_xy.predict(X_va_s)
        pe_rs.append(np.linalg.norm(p_xy - true_xy[va], axis=1))

    all_err = np.concatenate(ang_errs)
    all_pe = np.concatenate(pe_rs)
    return {
        "med_err_deg": float(np.median(all_err)),
        "p90_err_deg": float(np.percentile(all_err, 90)),
        "med_pe_r": float(np.median(all_pe)),
        "p90_pe_r": float(np.percentile(all_pe, 90)),
        "sec8_acc": float(np.mean(s8s)),
        "sec8_pm1_acc": float(np.mean(s8pm1s)),
        "quad4_acc": float(np.mean(q4s)),
        "fold_bg_shift_med": float(np.median(bg_shifts)),
    }


def main() -> None:
    t_start = time.perf_counter()
    data = np.load(CACHE_NPZ)
    v0 = data["v0"].astype(np.float64)
    V1 = data["V1"].astype(np.complex128)
    V500 = data["V500"].astype(np.complex128)
    cx = data["cx"].astype(np.float64)
    cy = data["cy"].astype(np.float64)
    inv_pos = data["inv_pos"]
    n_rows, M = V1.shape
    n_u = int(len(np.unique(inv_pos)))
    n_runs = n_rows // n_u

    # Normalized tank coordinates matching Step 0 verified orientation (img_y_down + -179.72 deg -> (-rx, -ry))
    xc, yc = 31.5, 31.5
    rx = cx - xc
    ry = cy - yc
    r_px_max = float(np.max(np.hypot(rx, ry)))  # 28.991 px (target centers max)
    # 19.5 cm tank dia -> R_tank = 97.5 mm; target dia = 1 cm (r = 5 mm, area = 29 px -> r_tgt_px = 3.04 px)
    r_tgt_px = float(np.sqrt(29.0 / np.pi))
    r_tank_est_px = r_px_max + r_tgt_px  # ~32.03 px (fits 64x64 tank image cleanly!)
    R_tank_m = 0.0975
    px_to_m = R_tank_m / r_tank_est_px

    # Map into src.cem_2d CCW frame (verified Step 0: flip_b=False, flip_i=False, shift=0, offset=-179.72 deg)
    x_cem_m = -rx * px_to_m
    y_cem_m = -ry * px_to_m
    x_norm = x_cem_m / R_tank_m
    y_norm = y_cem_m / R_tank_m
    grp_pos = inv_pos
    grp_blk = make_spatial_block_groups(x_norm, y_norm, n_grid=4)

    V1_r = V1.reshape(n_runs, n_u, M)
    V5_r = V500.reshape(n_runs, n_u, M)

    # ------------------------------------------------------------------
    # 1. Cross-session c_i transfer & 500 kHz reciprocity after H_i norm
    # ------------------------------------------------------------------
    print("=== 1. Cross-Session c_i Stability & Residual Reduction ===")
    r1_A = np.mean(V1_r[:6], axis=(0, 1))
    r5_A = np.mean(V5_r[:6], axis=(0, 1))
    r1_B = np.mean(V1_r[6:], axis=(0, 1))
    r5_B = np.mean(V5_r[6:], axis=(0, 1))
    ci_A = r5_A / r1_A
    ci_B = r5_B / r1_B
    _, a_A = align_alpha_complex(r5_A, r1_A, normalize=False)

    def rms_rel_pct(dv: np.ndarray, ref_norm: float) -> float:
        return 100.0 * float(np.median(np.linalg.norm(dv, axis=1) / ref_norm))

    n_A = float(np.linalg.norm(r5_A))
    n_B = float(np.linalg.norm(r5_B))
    A_1 = V1_r[:6].reshape(-1, M)
    A_5 = V5_r[:6].reshape(-1, M)
    B_1 = V1_r[6:].reshape(-1, M)
    B_5 = V5_r[6:].reshape(-1, M)

    cal_summary = {
        "session_A_runs": "0..5",
        "session_B_runs": "6..10",
        "A_raw_fd_pct": rms_rel_pct(A_5 - A_1, n_A),
        "A_fdW_alpha_pct": rms_rel_pct(A_5 - a_A * A_1, n_A),
        "A_fdC_ciA_pct": rms_rel_pct(A_5 - ci_A[None, :] * A_1, n_A),
        "B_fdC_ciA_stale_pct": rms_rel_pct(B_5 - ci_A[None, :] * B_1, n_B),
        "B_fdC_ciB_fresh_pct": rms_rel_pct(B_5 - ci_B[None, :] * B_1, n_B),
        "B_fdC_ciA_after_cm_rem_pct": rms_rel_pct(cm_remove(B_5 - ci_A[None, :] * B_1), n_B),
        "B_fdC_ciA_after_rank1_pct": rms_rel_pct(rank1_detrend(B_5 - ci_A[None, :] * B_1)[0], n_B),
        "B_fdC_ciB_after_rank1_pct": rms_rel_pct(rank1_detrend(B_5 - ci_B[None, :] * B_1)[0], n_B),
        "alpha_cplx_A_mag": float(abs(a_A)),
        "alpha_cplx_A_deg": float(np.degrees(np.angle(a_A))),
    }
    print(json.dumps(cal_summary, indent=2))

    # Check 500 kHz reciprocity AFTER dividing out static per-channel transfer function H500_hat = r5_B / v0_pred_ref!
    # First build src.cem_2d tank surrogate (r=0.0975 m, h_z=0.15 m, saline 5.37 S/m, I=1 mA)
    mesh = build_disk_mesh(radius=R_tank_m, n_rings=10, n_per_period=8, edges_per_el=2, n_el=16)
    fwd = CEMForward(mesh, h_z=0.15)
    sig_bg = np.full(mesh.n_tri, 5.37, dtype=np.float64)
    z_el = 1e-4
    A_cem = fwd.assemble(sig_bg, z_el)
    sym_err = check_symmetry(A_cem)
    phi_b, U_b, _ = fwd.solve_basis(sig_bg, z_el)
    recip_cem = float(np.max(np.abs(U_b - U_b.T)) / np.max(np.abs(U_b)))
    pairs_std = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    v_pred_std = extract_voltages(U_b, pairs_std) * 1e-3  # 1 mA
    J_cem = fwd.compute_jacobian(phi_b, pairs_std) * 1e-3  # (208, n_tri)
    r_v0_cem = float(np.corrcoef(v0, v_pred_std)[0, 1])

    # Estimate per-channel complex H_500 = r5_B / v_pred_std and H_1 = r1_B / v_pred_std (static transfer functions)
    H1_hat = r1_B / v_pred_std
    H5_hat = r5_B / v_pred_std
    # Reciprocity test on H-corrected Run 6!
    lookup = {(int(a), int(b), int(c), int(d)): (i, 1.0) for i, (a, b, c, d) in enumerate(pairs_std)}
    for i, (a, b, c, d) in enumerate(pairs_std):
        lookup[(int(b), int(a), int(c), int(d))] = (i, -1.0)
        lookup[(int(a), int(b), int(d), int(c))] = (i, -1.0)
        lookup[(int(b), int(a), int(d), int(c))] = (i, 1.0)
    rec_pairs = []
    seen = set()
    for i, (a, b, c, d) in enumerate(pairs_std):
        j, sg = lookup[(int(c), int(d), int(a), int(b))]
        pid = (min(i, j), max(i, j))
        if i != j and pid not in seen:
            seen.add(pid)
            rec_pairs.append((i, j, sg))
    ii = np.array([p[0] for p in rec_pairs])
    jj = np.array([p[1] for p in rec_pairs])
    sg = np.array([p[2] for p in rec_pairs])

    def rec_med_pct(X: np.ndarray) -> float:
        d = X[:, ii] - sg[None, :] * X[:, jj]
        dn = 0.5 * (np.abs(X[:, ii]) + np.abs(X[:, jj]))
        return float(np.median(np.median(100.0 * np.abs(d) / np.maximum(dn, 1e-30), axis=0)))

    V5_r6_cal = V5_r[6] / H5_hat[None, :]
    dV5_r6_cal = V5_r6_cal - np.mean(V5_r6_cal, axis=0, keepdims=True)
    V1_r6_cal = V1_r[6] / H1_hat[None, :]
    dV1_r6_cal = V1_r6_cal - np.mean(V1_r6_cal, axis=0, keepdims=True)
    # Physical fdEIT difference after dividing out static per-channel H_500 and H_1!
    dV_fd_Hcal = V5_r6_cal - V1_r6_cal
    dV_fd_Hcal_c = dV_fd_Hcal - np.mean(dV_fd_Hcal, axis=0, keepdims=True)
    rec_after_H = {
        "V1_raw_r6_pct": rec_med_pct(V1_r[6]),
        "V500_raw_r6_pct": rec_med_pct(V5_r[6]),
        "V500_Hcal_r6_pct": rec_med_pct(V5_r6_cal),
        "dV1_Hcal_r6_pct": rec_med_pct(dV1_r6_cal),
        "dV500_Hcal_r6_pct": rec_med_pct(dV5_r6_cal),
        "dVfd_Hcal_centered_r6_pct": rec_med_pct(dV_fd_Hcal_c),
        "dVfd_Hcal_Im_over_Re": float(np.linalg.norm(np.imag(dV_fd_Hcal_c)) / np.linalg.norm(np.real(dV_fd_Hcal_c))),
        "dV1_Hcal_Im_over_Re": float(np.linalg.norm(np.imag(dV1_r6_cal)) / np.linalg.norm(np.real(dV1_r6_cal))),
        "dV500_Hcal_Im_over_Re": float(np.linalg.norm(np.imag(dV5_r6_cal)) / np.linalg.norm(np.real(dV5_r6_cal))),
        "corr_real_dV1_vs_dVfd_Hcal": float(np.median([np.corrcoef(np.real(dV1_r6_cal[i]), np.real(dV_fd_Hcal_c[i]))[0, 1] for i in range(0, n_u, 15)])),
        "rel_shift_dV1_pct": float(100.0 * np.median(np.linalg.norm(dV1_r6_cal, axis=1) / np.linalg.norm(v_pred_std))),
        "rel_shift_dV500_pct": float(100.0 * np.median(np.linalg.norm(dV5_r6_cal, axis=1) / np.linalg.norm(v_pred_std))),
        "rel_shift_dVfd_pct": float(100.0 * np.median(np.linalg.norm(dV_fd_Hcal_c, axis=1) / np.linalg.norm(v_pred_std))),
        "cem2d_nodes": mesh.n_nodes,
        "cem2d_tris": mesh.n_tri,
        "cem2d_sym_err": sym_err,
        "cem2d_recip_err": recip_cem,
        "cem2d_r_v0": r_v0_cem,
    }
    print("\n=== 1b. Static H_i Correction & 500 kHz Reciprocity Check (Session B, Run 6) ===")
    print(json.dumps(rec_after_H, indent=2))

    # ------------------------------------------------------------------
    # 2. Leak-Free CV Benchmark (Session B runs 6..10 & All 11 runs)
    # ------------------------------------------------------------------
    print("\n=== 2. Leak-Free Localization CV (Ridge alpha=10.0) ===")
    cv_rows: List[Dict] = []
    modes = [
        "td_1khz_cplx", "td_1khz_mag", "sf_500khz_cplx",
        "fd_raw_cplx", "fd_raw_mag",
        "fdW_alpha_cplx", "fdW_mag",
        "fdC_ci_cplx", "fdC_ci_mag",
    ]
    # Evaluate on All 11 runs AND Session B (runs 6..10, cleanest!) + Session A (runs 0..5)
    datasets_cv = [
        ("all11", V1, V500, x_norm, y_norm, grp_pos, grp_blk),
        ("sessionA_r0_5", A_1, A_5, x_norm[: 6 * n_u], y_norm[: 6 * n_u], grp_pos[: 6 * n_u], grp_blk[: 6 * n_u]),
        ("sessionB_r6_10", B_1, B_5, x_norm[6 * n_u :], y_norm[6 * n_u :], grp_pos[6 * n_u :], grp_blk[6 * n_u :]),
    ]
    for dtag, v1d, v5d, xn, yn, gp, gb in datasets_cv:
        for split_tag, grps in [("pos_group5", gp), ("spatial_blk4x4", gb)]:
            for m in modes:
                if dtag == "sessionA_r0_5" and m not in ("td_1khz_cplx", "fdW_alpha_cplx", "fdC_ci_cplx", "fdC_ci_mag"):
                    continue
                res = eval_cv_ridge(v1d, v5d, xn, yn, grps, mode=m, alpha_ridge=10.0, drift_mit="none")
                row = {"dataset": dtag, "cv_split": split_tag, "mode": m, "drift_mit": "none", **res}
                cv_rows.append(row)
                if dtag in ("all11", "sessionB_r6_10"):
                    print(f"  [{dtag:14s} | {split_tag:14s} | {m:15s}] med={res['med_err_deg']:5.2f}° "
                          f"p90={res['p90_err_deg']:5.2f}° PE/R={res['med_pe_r']:.4f} "
                          f"S8={res['sec8_acc']:.3f} Q4={res['quad4_acc']:.3f} bg={res['fold_bg_shift_med']:.4f}")

    # Drift mitigation ablation on all11 (4x4 block CV) & fdC_ci_cplx / fdW_alpha_cplx / raw_fd
    print("\n--- Drift mitigation ablation (all11, spatial_blk4x4) ---")
    for m in ("fd_raw_cplx", "fdW_alpha_cplx", "fdC_ci_cplx"):
        for dm in ("none", "cm_remove", "rank1_detrend"):
            res = eval_cv_ridge(V1, V500, x_norm, y_norm, grp_blk, mode=m, alpha_ridge=10.0, drift_mit=dm)
            cv_rows.append({"dataset": "all11", "cv_split": "spatial_blk4x4", "mode": m, "drift_mit": dm, **res})
            print(f"  [{m:15s} | {dm:13s}] med={res['med_err_deg']:5.2f}° PE/R={res['med_pe_r']:.4f} S8={res['sec8_acc']:.3f} bg={res['fold_bg_shift_med']:.4f}")

    # Cross-session generalization test: Train on Session A (runs 0..5), Test on Session B (runs 6..10) with c_i_A vs fresh c_i_B!
    print("\n--- Cross-session transfer (Train r0..5 -> Test r6..10, 40 deg/PE check) ---")
    cs_rows = []
    for label, c_te, dm in [
        ("stale_ciA_none", ci_A, "none"),
        ("stale_ciA_cm_remove", ci_A, "cm_remove"),
        ("stale_ciA_rank1_detrend", ci_A, "rank1_detrend"),
        ("fresh_ciB_none", ci_B, "none"),
        ("fresh_ciB_rank1_detrend", ci_B, "rank1_detrend"),
    ]:
        D_tr = (A_5 - ci_A[None, :] * A_1) / np.linalg.norm(r5_A)
        D_te = (B_5 - c_te[None, :] * B_1) / np.linalg.norm(r5_B)
        bg_norm_med = float(np.median(np.linalg.norm(D_te, axis=1)))
        if dm == "cm_remove":
            D_tr, D_te = cm_remove(D_tr), cm_remove(D_te)
        elif dm == "rank1_detrend":
            D_tr, u_ax = rank1_detrend(D_tr)
            D_te, _ = rank1_detrend(D_te, u_axis=u_ax)
        X_tr = np.hstack([np.real(D_tr), np.imag(D_tr)])
        X_te = np.hstack([np.real(D_te), np.imag(D_te)])
        mu, sd = X_tr.mean(axis=0, keepdims=True), np.where(X_tr.std(axis=0, keepdims=True) > 1e-12, X_tr.std(axis=0, keepdims=True), 1.0)
        ta_tr = np.arctan2(y_norm[: 6 * n_u], x_norm[: 6 * n_u])
        ta_te = np.arctan2(y_norm[6 * n_u :], x_norm[6 * n_u :])
        reg = Ridge(alpha=10.0).fit((X_tr - mu) / sd, np.column_stack([np.cos(ta_tr), np.sin(ta_tr)]))
        pcs = reg.predict((X_te - mu) / sd)
        pa = np.arctan2(pcs[:, 1], pcs[:, 0])
        err = np.degrees(np.abs(np.angle(np.exp(1j * (pa - ta_te)))))
        a0, a1 = bin_acc_pm1(ang_to_bin(pa, 8), ang_to_bin(ta_te, 8), 8)
        q4, _ = bin_acc_pm1(ang_to_bin(pa, 4), ang_to_bin(ta_te, 4), 4)
        reg_xy = Ridge(alpha=10.0).fit((X_tr - mu) / sd, np.column_stack([x_norm[: 6 * n_u], y_norm[: 6 * n_u]]))
        pxy = reg_xy.predict((X_te - mu) / sd)
        pe_r = float(np.median(np.linalg.norm(pxy - np.column_stack([x_norm[6 * n_u :], y_norm[6 * n_u :]]), axis=1)))
        cs_row = {"transfer": label, "med_err_deg": float(np.median(err)), "p90_err_deg": float(np.percentile(err, 90)),
                  "med_pe_r": pe_r, "sec8_acc": a0, "sec8_pm1_acc": a1, "quad4_acc": q4, "te_dV_norm_med": bg_norm_med}
        cs_rows.append(cs_row)
        print(f"  [{label:26s}] med={cs_row['med_err_deg']:6.2f}° p90={cs_row['p90_err_deg']:6.2f}° PE/R={pe_r:.4f} S8={a0:.3f} ||dV||_te={bg_norm_med:.4f}")

    # Save CV CSV
    cv_csv = RES_DIR / "expB_calibration_and_cv.csv"
    cv_fields = ["dataset", "cv_split", "mode", "drift_mit", "med_err_deg", "p90_err_deg", "med_pe_r", "p90_pe_r", "sec8_acc", "sec8_pm1_acc", "quad4_acc", "fold_bg_shift_med"]
    with open(cv_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cv_fields)
        w.writeheader()
        for r in cv_rows:
            w.writerow(r)

    # ------------------------------------------------------------------
    # 3. Stratified Reconstruction & TinyGN_grid96_k12 Sharp vs Damped
    # ------------------------------------------------------------------
    print("\n=== 3. Stratified Complex fdEIT Reconstruction (n=36, Run 6 Session B) ===")
    # Select 36 stratified positions from Run 6 (3 radial bands x 4 quadrants x 3 each)
    r_n6 = np.hypot(x_norm[6 * n_u : 7 * n_u], y_norm[6 * n_u : 7 * n_u])
    ang6 = np.mod(np.degrees(np.arctan2(y_norm[6 * n_u : 7 * n_u], x_norm[6 * n_u : 7 * n_u])), 360.0)
    rng = np.random.default_rng(SEED)
    sel_local = []
    for rlo, rhi in [(0.0, 0.35), (0.35, 0.68), (0.68, 0.92)]:
        for q in range(4):
            cand = np.where((r_n6 >= rlo) & (r_n6 < rhi) & (ang6 >= q * 90.0) & (ang6 < (q + 1) * 90.0))[0]
            pick = rng.choice(cand, size=min(3, len(cand)), replace=False)
            sel_local.extend(pick.tolist())
    sel_local = np.array(sorted(sel_local), dtype=int)
    n_sel = len(sel_local)
    print(f"  Stratified n_sel={n_sel} positions across 3 radial bands x 4 quadrants")

    xy_tri_m = mesh.tri_centroid  # (n_tri, 2) m
    xy_sel_m = np.column_stack([x_cem_m[6 * n_u + sel_local], y_cem_m[6 * n_u + sel_local]])
    # Also prepare raw uncalibrated fdC (Session B global phase rotated to maximize Re alignment with H-cal fdC)
    dV_fd_raw_ci = (V5_r[6] - ci_B[None, :] * V1_r[6])
    dV_fd_raw_ci_c = dV_fd_raw_ci - np.mean(dV_fd_raw_ci, axis=0, keepdims=True)
    # Global phase alignment (scalar!) for raw fdC — preserves per-channel H500 mismatch honestly
    ph_opt = float(np.angle(np.vdot(np.real(dV_fd_Hcal_c[sel_local]).ravel(), dV_fd_raw_ci_c[sel_local].ravel())))
    dV_fd_raw_globph = np.real(dV_fd_raw_ci_c[sel_local] * np.exp(-1j * ph_opt))

    # Build SVDs once on src.cem_2d homogeneous Jacobian J_cem (208 x n_tri)
    Ut, svt, Vtt, sct, trt = build_weighted_tikh_svd(J_cem, p=0.0)
    Un, svn, Vtn, scn, trn = build_weighted_tikh_svd(J_cem, p=0.50)
    lam_grid = np.logspace(-4, 2, 25)

    # Compare modalities:
    # (a) td_1khz_Hcal_Re (neg_ds, potato < saline)
    # (b) fd_Hcal_Re (pos_ds, potato d_sigma = +2.085 S/m > 0!)
    # (c) fdC_raw_ci_globph (pos_ds, NO per-channel H500 division -> shows raw receiver mismatch effect!)
    modalities_rec = [
        ("td_1khz_Hcal_Re", np.real(dV1_r6_cal[sel_local]), -1.0),
        ("fd_500_1k_Hcal_Re", np.real(dV_fd_Hcal_c[sel_local]), +1.0),
        ("fdC_ci_raw_globph", dV_fd_raw_globph, +1.0),
    ]

    recon_rows: List[Dict] = []
    plot_bundle: Dict = {
        "tri_xy_mm": (xy_tri_m * 1000.0).tolist(),
        "tri_elems": mesh.element.tolist(),
        "nodes_mm": (mesh.node * 1000.0).tolist(),
        "R_tank_mm": R_tank_m * 1000.0,
        "sel_xy_mm": (xy_sel_m * 1000.0).tolist(),
        "examples": {},
        "regime_curve": [],
    }

    # Build polar grid projector P (96 x n_tri) once
    xy_norm_tri = xy_tri_m / R_tank_m
    P_g, xy_g_norm = build_polar_grid_projector(xy_norm_tri, mesh.tri_area, r_brain=1.0, n_r=6, n_th=16)
    xy_g_m = xy_g_norm * R_tank_m

    # Quantized int8 simulator helper (signed)
    def run_tinygn_signed(R_n: np.ndarray, DV: np.ndarray, rank: int = 12):
        R_g = P_g @ R_n
        U_f, V_f = compress_projector_svd(R_g, rank=rank)
        t0 = time.perf_counter()
        ds_fp = (U_f @ (V_f @ DV.T)).T
        ms_fp = 1e3 * (time.perf_counter() - t0) / DV.shape[0]
        # Signed int8 sim matching src.tinygn.eval_svd_int8_sim quantization scheme
        mx_v = np.max(np.abs(V_f), axis=1)
        sV = np.where(mx_v > 0, mx_v / 127.0, 1.0).astype(np.float32)
        Vq = np.clip(np.round(V_f / sV[:, None]), -127, 127).astype(np.int8)
        mx_u = np.max(np.abs(U_f), axis=0)
        sU = np.where(mx_u > 0, mx_u / 127.0, 1.0).astype(np.float32)
        Uq = np.clip(np.round(U_f / sU[None, :]), -127, 127).astype(np.int8)
        ds_i8 = np.empty_like(ds_fp)
        t0 = time.perf_counter()
        for i in range(DV.shape[0]):
            x32 = DV[i].astype(np.float32)
            mx_x = float(np.max(np.abs(x32)))
            sA = mx_x / 127.0 if mx_x > 0 else 1.0
            xq = np.clip(np.round(x32 / sA), -127, 127).astype(np.int8)
            h_f = (Vq.astype(np.int32) @ xq.astype(np.int32)).astype(np.float32) * (sV * np.float32(sA))
            mx_h = float(np.max(np.abs(h_f * sU)))
            sH = mx_h / 127.0 if mx_h > 0 else 1.0
            hq = np.clip(np.round((h_f * sU) / sH), -127, 127).astype(np.int8)
            ds_i8[i] = ((Uq.astype(np.int32) @ hq.astype(np.int32)).astype(np.float32) * np.float32(sH)).astype(np.float64)
        ms_i8 = 1e3 * (time.perf_counter() - t0) / DV.shape[0]
        ds_dir = (R_g @ DV.T).T
        G, k = U_f.shape
        est_bytes = int(k * (G + M) + 8 * k + 8 * G + 4)
        macs = int(k * (G + M))
        return ds_dir, ds_fp, ds_i8, ms_fp, ms_i8, est_bytes, macs

    for mod_name, DV_sub, sgn in modalities_rec:
        _, lam_l_t = gcv_and_lcurve(Ut, svt, trt, DV_sub, lam_grid)
        _, lam_l_n = gcv_and_lcurve(Un, svn, trn, DV_sub, lam_grid)
        # Also test L-curve vs damped lambda_rel in {10.0, 50.0}
        lam_specs = [
            ("Lcurve", lam_l_t, lam_l_n),
            ("damped_10", 10.0, 10.0),
            ("damped_50", 50.0, 50.0),
        ]
        for ltag, lt, ln in lam_specs:
            R_t = projector_from_svd(Ut, svt, Vtt, sct, trt, lt)
            R_n = projector_from_svd(Un, svn, Vtn, scn, trn, ln)

            t0 = time.perf_counter()
            ds_t_all = (R_t @ DV_sub.T).T
            ms_t = 1e3 * (time.perf_counter() - t0) / n_sel
            t0 = time.perf_counter()
            ds_n_all = (R_n @ DV_sub.T).T
            ms_n = 1e3 * (time.perf_counter() - t0) / n_sel

            ds_dir, ds_k12_fp, ds_k12_i8, ms_fp, ms_i8, est_b, macs = run_tinygn_signed(R_n, DV_sub, rank=12)

            # Cosines k12 vs direct, fp32 vs int8_sim
            cos_k12_dir = float(np.median([np.dot(ds_dir[i], ds_k12_fp[i]) / max(np.linalg.norm(ds_dir[i]) * np.linalg.norm(ds_k12_fp[i]), 1e-30) for i in range(n_sel)]))
            cos_fp_i8 = float(np.median([np.dot(ds_k12_fp[i], ds_k12_i8[i]) / max(np.linalg.norm(ds_k12_fp[i]) * np.linalg.norm(ds_k12_i8[i]), 1e-30) for i in range(n_sel)]))

            # Run Huber_IRLS_GN only at L-curve (representative speed/accuracy)
            methods_here = [
                ("Tikhonov_p000", ds_t_all, xy_tri_m, lt, ms_t, 0, 0, np.nan, np.nan),
                ("NOSER_p050", ds_n_all, xy_tri_m, ln, ms_n, 0, 0, np.nan, np.nan),
                ("TinyGN_grid96_dir", ds_dir, xy_g_m, ln, ms_fp, 96 * M + 12 * 96 + 4, 96 * M, 1.0, np.nan),
                ("TinyGN_grid96_k12_fp32", ds_k12_fp, xy_g_m, ln, ms_fp, est_b, macs, cos_k12_dir, 1.0),
                ("TinyGN_grid96_k12_int8sim", ds_k12_i8, xy_g_m, ln, ms_i8, est_b, macs, cos_k12_dir, cos_fp_i8),
            ]
            if ltag == "Lcurve":
                ds_h_list = []
                t_h = []
                for i in range(n_sel):
                    dh, _, msh = huber_irls_gn_solve(J_cem, DV_sub[i], lam_rel=ln, p=0.50)
                    ds_h_list.append(dh)
                    t_h.append(msh)
                methods_here.append(("Huber_IRLS_GN_p050", np.vstack(ds_h_list), xy_tri_m, ln, float(np.mean(t_h)), 0, 0, np.nan, np.nan))

            for mname, ds_mat, crd, lam_u, ms_u, eb, mc, ck, ci8 in methods_here:
                mets = [greit_metrics(ds_mat[i], crd, xy_sel_m[i], R_m=R_tank_m, sign=sgn) for i in range(n_sel)]
                row = {
                    "modality": mod_name,
                    "lam_tag": ltag,
                    "lam_rel": float(lam_u),
                    "method": mname,
                    "n_sel": n_sel,
                    "med_pe_r": float(np.nanmedian([m["pe_r"] for m in mets])),
                    "med_pe_mm": float(np.nanmedian([m["pe_mm"] for m in mets])),
                    "med_mae_deg": float(np.nanmedian([m["mae_deg"] for m in mets])),
                    "sec8_acc": float(np.mean([m["sec8_ok"] for m in mets])),
                    "sec8_pm1_acc": float(np.mean([m["sec8_pm1"] for m in mets])),
                    "quad4_acc": float(np.mean([m["quad4_ok"] for m in mets])),
                    "med_res": float(np.nanmedian([m["res"] for m in mets])),
                    "med_ar": float(np.nanmedian([m["ar"] for m in mets])),
                    "med_sd": float(np.nanmedian([m["sd"] for m in mets])),
                    "cos_k12_vs_dir": ck,
                    "cos_fp32_vs_int8": ci8,
                    "est_int8_bytes": eb,
                    "macs_per_frame": mc,
                    "cpu_ms_per_frame": float(ms_u),
                    "byte_scope": ESTIMATED_INT8_BYTES_TAG if eb else "",
                    "eval_scope": SIMULATED_INT8_EVAL_TAG if "int8" in mname else "",
                    "timing_scope": DESKTOP_CPU_TIMING_TAG,
                }
                recon_rows.append(row)
                print(f"  [{mod_name:18s} | {ltag:9s} | {mname:25s}] PE/R={row['med_pe_r']:.3f} ({row['med_pe_mm']:4.1f}mm) "
                      f"MAE={row['med_mae_deg']:5.1f}° S8={row['sec8_acc']:.3f} Q4={row['quad4_acc']:.3f} "
                      f"cosK12={row['cos_k12_vs_dir']:.3f} ms={row['cpu_ms_per_frame']:.3f}")

            if mod_name == "fd_500_1k_Hcal_Re" and ltag in ("Lcurve", "damped_10"):
                # Save mid-periph example (index ~25) for plot
                ex_i = 25 if n_sel > 25 else 0
                plot_bundle["examples"][f"fd_Hcal_{ltag}"] = {
                    "idx": int(ex_i),
                    "true_xy_mm": (xy_sel_m[ex_i] * 1000.0).tolist(),
                    "NOSER": (sgn * ds_n_all[ex_i]).tolist(),
                    "TinyGN_i8": (sgn * ds_k12_i8[ex_i]).tolist(),
                    "xy_g_mm": (xy_g_m * 1000.0).tolist(),
                    "lam_rel": float(ln),
                }
            if mod_name == "fdC_ci_raw_globph" and ltag == "Lcurve":
                ex_i = 25 if n_sel > 25 else 0
                plot_bundle["examples"]["fdC_raw_Lcurve"] = {
                    "idx": int(ex_i),
                    "true_xy_mm": (xy_sel_m[ex_i] * 1000.0).tolist(),
                    "NOSER": (sgn * ds_n_all[ex_i]).tolist(),
                    "lam_rel": float(ln),
                }

        # Fine lambda sweep for TinyGN_grid96_k12 regime curve (fd_500_1k_Hcal_Re & td_1khz_Hcal_Re)
        if mod_name in ("fd_500_1k_Hcal_Re", "td_1khz_Hcal_Re"):
            for lam_sw in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 50.0, 100.0]:
                R_n = projector_from_svd(Un, svn, Vtn, scn, trn, lam_sw)
                ds_dir, ds_fp, ds_i8, _, _, _, _ = run_tinygn_signed(R_n, DV_sub, rank=12)
                c_kd = float(np.median([np.dot(ds_dir[i], ds_fp[i]) / max(np.linalg.norm(ds_dir[i]) * np.linalg.norm(ds_fp[i]), 1e-30) for i in range(n_sel)]))
                c_fi = float(np.median([np.dot(ds_fp[i], ds_i8[i]) / max(np.linalg.norm(ds_fp[i]) * np.linalg.norm(ds_i8[i]), 1e-30) for i in range(n_sel)]))
                m_dir = [greit_metrics(ds_dir[i], xy_g_m, xy_sel_m[i], R_tank_m, sign=sgn)["pe_r"] for i in range(n_sel)]
                m_k12 = [greit_metrics(ds_i8[i], xy_g_m, xy_sel_m[i], R_tank_m, sign=sgn)["pe_r"] for i in range(n_sel)]
                R_g = P_g @ R_n
                _, sg_vals, _ = np.linalg.svd(R_g, full_matrices=False)
                plot_bundle["regime_curve"].append({
                    "modality": mod_name,
                    "lam_rel": lam_sw,
                    "s12_over_s1": float(sg_vals[11] / sg_vals[0]),
                    "cos_k12_vs_dir": c_kd,
                    "cos_fp32_vs_int8": c_fi,
                    "med_pe_r_dir": float(np.nanmedian(m_dir)),
                    "med_pe_r_k12_i8": float(np.nanmedian(m_k12)),
                })

    # Save recon CSV
    rec_csv = RES_DIR / "expB_recon_and_tinygn.csv"
    rec_fields = list(recon_rows[0].keys())
    with open(rec_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rec_fields)
        w.writeheader()
        for r in recon_rows:
            w.writerow(r)

    summary = {
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "scope_labels": [
            "SURROGATE_TANK_MESH_APPROX", "NON_CLINICAL_PHANTOM",
            "NO_500KHZ_EMPTY_TANK_NOISE", "ESTIMATED_INT8_BYTES",
            "SIMULATED_INT8_EVAL", "DESKTOP_CPU_TIMING_ONLY",
        ],
        "calibration_and_session": cal_summary,
        "reciprocity_after_H_cal": rec_after_H,
        "cross_session_transfer": cs_rows,
        "px_to_m_assumption": {"xc": xc, "yc": yc, "r_px_max": r_px_max, "r_tgt_px": r_tgt_px, "r_tank_est_px": r_tank_est_px, "R_tank_m": R_tank_m},
        "global_phase_opt_deg_fdC_raw": float(np.degrees(ph_opt)),
        "stratified_n_sel": n_sel,
        "plot_bundle_note": "Saved to lit_cache/14833292/expB_plot_bundle.json (gitignored)",
    }
    (RES_DIR / "expB_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "lit_cache/14833292/expB_plot_bundle.json").write_text(json.dumps(plot_bundle))
    print(f"\nSaved {cv_csv.name}, {rec_csv.name}, expB_summary.json in {time.perf_counter()-t_start:.2f}s")


if __name__ == "__main__":
    main()
