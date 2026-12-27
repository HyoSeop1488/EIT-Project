#!/usr/bin/env python3
"""Step 2 — Exp C (Faulty / Detached & Displaced Single-Electrode Robustness + Belt Angle)
         & Exp D (True Additive Correlated Drift & Joint Temporal-Frequency Shrinkage).

Exp C:
  - Single-electrode faults on G2a D1_matched (e0, lower ring z=44 mm):
      (i)   fault_highZ_100x       (100x z_l on e0, both freqs)
      (ii)  fault_detached_1000x   (1000x z_l on e0, both freqs; cached from Step 0)
      (iii) fault_disp_tang_2deg   (+2.0 deg tangential jump on e0)
      (iv)  fault_disp_ax_3mm      (+3.0 mm axial jump on e0)
  - Dynamically masks e0 using src/protocols.py (verified: opp8=72/96, skip5=144/192).
  - Compares 3 per-fault strategies on 30 mm center hem_wmsc & gbm_flat:
      (a) Baseline L2 + full P_perp (unprotected)
      (b) e0 channel masking + CLEANLY REBUILT masked P_perp (never full P_perp after zeroing!)
      (c) Huber / Hybrid L1/L2 robust IRLS projection + MW-Born cosine-matched localization
  - Global azimuthal belt shifts: delta_theta in {+1.5, +3.0, -3.0} deg
      (d) Single-frame global belt-angle estimation (U_ref grid/GN + fdC minimization, MSF-EIT 25663555 inspired)

Exp D (ZERO extra FVM solves!):
  - Fixes stage3c_loc_stress variance-scaling confound: keeps white-noise floor FIXED at
    SNR_white in {75, 70} dB, and ADDS correlated drift on top:
      n = n_white(SNR_white) + alpha * u_drift   (alpha in {0.0, 0.5, 1.0, 2.0, 4.0} * sigma_white)
    for BOTH:
      * uniform_cm           (pure uniform common-mode)
      * smooth_dipole_drift  (smooth spatial mode matching 19934632 mean_r ~ +0.74..+0.83)
      * multi_frame_K8_ramp  (K=8 frames, slow linear drift ramp across frames)
  - Evaluates raw vs CM-rem vs rank-1 / temporal-detrend shrinkage on cached exact nonlinear
    held-out test_ID (N=36) & test_OOD (N=18) from stage3c_loc_stress.

Saves:
  - results/expC_faulty_electrodes.csv
  - results/expC_belt_angle_est.csv
  - results/expD_additive_drift.csv
  - results/expC_expD_meta.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3d_common as s3d  # noqa: E402

sc = s3d.sc
lsc = s3d.lsc

PATH_LIST = ("hem_clot", "gbm", "edema")
PATH_TO_BIN = {"hem_clot": 0, "gbm": 1, "edema": 1}


def angle_to_sector8(deg: float) -> int:
    return int(((deg + 22.5) % 360.0) // 45.0)


def circ_angle_err_deg(pred_deg: float, true_deg: float) -> float:
    return float(abs(((pred_deg - true_deg + 180.0) % 360.0) - 180.0))


def huber_irls_project(Q: np.ndarray, y: np.ndarray, n_iter: int = 15, k_huber: float = 1.345) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust Huber L1/L2 IRLS projection of y onto Q^perp.

    Returns (r_final, c_hat, w_final) where r_final = y - Q @ c_hat.
    Uses MAD scale floor to avoid division by zero on clean vectors.
    """
    n = y.shape[0]
    if Q.shape[1] == 0:
        return y.copy(), np.zeros(0, dtype=np.float64), np.ones(n, dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    c = np.zeros(Q.shape[1], dtype=np.float64)
    reg = 1e-12 * np.eye(Q.shape[1], dtype=np.float64)
    for _ in range(n_iter):
        Qw = Q * w[:, None]
        lhs = Qw.T @ Q + reg
        rhs = Qw.T @ y
        c = np.linalg.solve(lhs, rhs)
        r = y - Q @ c
        mad = float(np.median(np.abs(r)))
        scale = max(1.4826 * mad, 1e-10 * float(np.linalg.norm(y)) / np.sqrt(max(n, 1)), 1e-18)
        delta = k_huber * scale
        abs_r = np.abs(r)
        w_new = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
        if np.max(np.abs(w_new - w)) < 1e-4:
            w = w_new
            break
        w = w_new
    r_final = y - Q @ c
    return r_final, c, w


def channel_weights_from_real(w_real: np.ndarray, M: int) -> np.ndarray:
    """Combine Re/Im weights (2M,) into per-channel weight (M,) using min(w_re, w_im)."""
    return np.minimum(w_real[:M], w_real[M:])


def run_exp_c(grid, diel, s2, cases, protos, base_store, ctr_store, new_cache, tr) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    print("\n=== STEP 2A: EXP C — FAULTY / DETACHED / DISPLACED SINGLE ELECTRODE & BELT ANGLE ===", flush=True)
    th0, zs0, _ = sc.make_geom_coords("G2a")
    patches0, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
    b_d1 = s3d.load_base_dict(base_store, grid, diel, "D1_matched", "G2a")
    v1_b = sc.extract_all_protocols(b_d1["U1"], protos)
    v2_b = sc.extract_all_protocols(b_d1["U2"], protos)
    n2_b = {p: float(np.linalg.norm(v2_b[p])) for p in s3d.PROTS}
    c_b = {p: v2_b[p] / v1_b[p] for p in s3d.PROTS}

    # Precompute D1 raw Jacobians (for full AND cleanly masked P_perp!)
    jac_d1 = s3d.build_raw_jacobians_for_cond(grid, diel, "G2a", b_d1, 0.0)
    Q_full = {}
    Q_mask = {}
    mask_e0 = {}
    for p in s3d.PROTS:
        m = s3d.touching_mask_from_src(protos, p, bad_el=0)
        mask_e0[p] = m
        F_full = s3d.make_F_pz_from_jacs(jac_d1, b_d1, protos, p, ch_mask=None)
        Q_full[p] = sc.make_ortho_basis_real(F_full, rank=48)
        F_msk = s3d.make_F_pz_from_jacs(jac_d1, b_d1, protos, p, ch_mask=m)
        # Drop exact zero/near-zero columns from masked e0 cleanly via SVD tolerance
        Q_mask[p] = sc.make_ortho_basis_real(F_msk, rank=None)
        print(f"  {p:14s}: surviving={int(m.sum())}/{len(m)} | Q_full rank={Q_full[p].shape[1]} | Q_masked rank={Q_mask[p].shape[1]}", flush=True)

    # Build MW-Born model for cosine-matched localization check on outlier-protected channels
    bm = lsc.BrainAdjointModel(grid, b_d1["gam1"], b_d1["gam2"], b_d1["X1"], b_d1["X2"], protos, s3d.PROTS)
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    # 8 reference sector templates at r=35 mm, z=56 mm, d=30 mm (or closest valid brain-only point per sector)
    sec_templates = {}
    cid_hem = "hem_clot_yang16_cd_wmscaled"
    cid_gbm = "gbm_rasool_solid_flat_er15"
    for p in s3d.PROTS:
        sec_templates[p] = {}
        for cid in (cid_hem, cid_gbm):
            cc_obj = cases[cid]
            g1_i = sc.admittivity(cc_obj.sigma_f1, cc_obj.eps_r_f1, diel["f1_hz"], diel["eps0"])
            g2_i = sc.admittivity(cc_obj.sigma_f2, cc_obj.eps_r_f2, diel["f2_hz"], diel["eps0"])
            tmps = []
            degs = []
            for sec in range(8):
                deg = sec * 45.0
                for r_try in (35.0, 30.0, 25.0):
                    cx = float(center_xy[0] + r_try * np.cos(np.deg2rad(deg)))
                    cy = float(center_xy[1] + r_try * np.sin(np.deg2rad(deg)))
                    b_idx, st = bm.sphere_brain_indices([cx, cy, sc.Z_BELT_MM], 30.0)
                    if st["skull_frac_geom"] == 0.0 and st["scalp_air_frac_geom"] == 0.0 and st["n_brain"] >= 50:
                        gb1, gb2 = bm.gam1_brain[b_idx], bm.gam2_brain[b_idx]
                        dg1 = 3.0 * gb1 * (g1_i - gb1) / (g1_i + 2.0 * gb1)
                        dg2 = 3.0 * gb2 * (g2_i - gb2) / (g2_i + 2.0 * gb2)
                        dv1 = bm.S1_lin[p][:, b_idx] @ dg1
                        dv2 = bm.S2_lin[p][:, b_idx] @ dg2
                        tmps.append(dv2 - c_b[p] * dv1)
                        degs.append(deg)
                        break
            sec_templates[p][cid] = (tmps, degs)

    # Cached 30 mm center lesion ddvs + 1 sector-0 mid-periph lesion (from stage3c_expB_sectors cache if present)
    les_ddv_ctr = {}
    for cid in (cid_hem, cid_gbm):
        v1l = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U1"], protos)
        v2l = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U2"], protos)
        for p in s3d.PROTS:
            les_ddv_ctr[(p, cid)] = sc.calibrate_ci_complex(v1l[p], v2l[p], v1_b[p], v2_b[p])["ddv_fd_c"]

    # Also load 1 off-center sector-2 (90 deg, opposite side of e0 at 0 deg) & sector-0 (0 deg, right under e0!)
    # from _cache_stage3c_expB_sectors.npz for honest localization MAE/sector8 test!
    sec_cache = s3d.load_cache_dict(s3d.CACHE_DIR / "_cache_stage3c_expB_sectors.npz")
    loc_test_items = []
    for sec in (0, 2, 4):
        deg = sec * 45.0
        for cid in (cid_hem, cid_gbm):
            k1, k2 = f"G2a_d30_s{sec}_{cid}_U1", f"G2a_d30_s{sec}_{cid}_U2"
            if k1 in sec_cache and k2 in sec_cache:
                v1l = sc.extract_all_protocols(sec_cache[k1], protos)
                v2l = sc.extract_all_protocols(sec_cache[k2], protos)
                ddv_d = {p: sc.calibrate_ci_complex(v1l[p], v2l[p], v1_b[p], v2_b[p])["ddv_fd_c"] for p in s3d.PROTS}
                loc_test_items.append((sec, deg, cid, ddv_d))
    print(f"  Loaded {len(loc_test_items)} exact NL sector lesions for Exp C localization check.", flush=True)

    # Helper to solve or load single-el faults
    dirty = False

    def _get_or_solve_fault(tag: str, patches, z1v, z2v, maxiter: int = 4000):
        nonlocal dirty
        k1, k2 = f"G2a_D1_{tag}_U1", f"G2a_D1_{tag}_U2"
        if k1 in new_cache and k2 in new_cache:
            return new_cache[k1], new_cache[k2]
        U1, _, U2, _, s1, s2_ = s3d.solve_f1_f2_pair(
            grid, b_d1["gam1"], b_d1["gam2"], patches, z1v, z2v, b_d1["X1"], b_d1["X2"], tr, maxiter=maxiter,
        )
        print(f"  [solve fault {tag:22s}] f1={s1['solve_time_s']:.2f}s({s1['max_iters']}it/res={s1['max_rel_res']:.1e}) "
              f"f2={s2_['solve_time_s']:.2f}s({s2_['max_iters']}it/res={s2_['max_rel_res']:.1e})", flush=True)
        new_cache[k1], new_cache[k2] = U1, U2
        dirty = True
        return U1, U2

    z1_100 = np.full(16, b_d1["z1"], dtype=np.complex128); z1_100[0] = 100.0 * b_d1["z1"]
    z2_100 = np.full(16, b_d1["z2"], dtype=np.complex128); z2_100[0] = 100.0 * b_d1["z2"]
    z1_1000 = np.full(16, b_d1["z1"], dtype=np.complex128); z1_1000[0] = 1000.0 * b_d1["z1"]
    z2_1000 = np.full(16, b_d1["z2"], dtype=np.complex128); z2_1000[0] = 1000.0 * b_d1["z2"]

    dth_2 = np.zeros(16); dth_2[0] = np.deg2rad(2.0)
    patches_t2, _ = sc.build_smooth_electrodes(grid, th0 + dth_2, zs0, 5.0, 5.0, diel["a_elec_m2"])
    dz_3 = np.zeros(16); dz_3[0] = 3.0
    patches_z3, _ = sc.build_smooth_electrodes(grid, th0, zs0 + dz_3, 5.0, 5.0, diel["a_elec_m2"])

    faults = [
        ("fault_highZ_100x",     *_get_or_solve_fault("fault_highZ_100x", patches0, z1_100, z2_100)),
        ("fault_detached_1000x", *_get_or_solve_fault("fault_detached_1000x", patches0, z1_1000, z2_1000)),
        ("fault_disp_tang_2deg", *_get_or_solve_fault("fault_disp_tang_2deg", patches_t2, b_d1["z1"], b_d1["z2"])),
        ("fault_disp_ax_3mm",    *_get_or_solve_fault("fault_disp_ax_3mm", patches_z3, b_d1["z1"], b_d1["z2"])),
    ]

    # Solve global azimuthal belt shifts: +1.5, +3.0, -3.0 deg
    belt_shifts = (1.5, 3.0, -3.0)
    belt_Us = {}
    for ddeg in belt_shifts:
        tag = f"belt_shift_{ddeg:+.1f}deg".replace("+", "p").replace("-", "m").replace(".", "p")
        patches_b, _ = sc.build_smooth_electrodes(grid, th0 + np.deg2rad(ddeg), zs0, 5.0, 5.0, diel["a_elec_m2"])
        belt_Us[ddeg] = _get_or_solve_fault(tag, patches_b, b_d1["z1"], b_d1["z2"])
    if dirty:
        s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)
        dirty = False

    def _cosine_loc(y_obs: np.ndarray, Q_use: np.ndarray, w_real: np.ndarray, p: str, cid: str, m_ch: np.ndarray | None = None):
        """MW-Born cosine-matched sector8 localization under projector Q_use and optional weights."""
        tmps, degs = sec_templates[p][cid]
        scores = []
        w_sqrt = np.sqrt(np.maximum(w_real, 0.0))
        yo = y_obs * w_sqrt
        # Use weighted projection onto Q_use^perp if Huber weights non-uniform
        if np.min(w_real) < 0.999:
            Qw = Q_use * w_real[:, None]
            lhs = Qw.T @ Q_use + 1e-12 * np.eye(Q_use.shape[1])
            c_y = np.linalg.solve(lhs, Qw.T @ y_obs)
            ry = (y_obs - Q_use @ c_y) * w_sqrt
        else:
            ry = y_obs - Q_use @ (Q_use.T @ y_obs)
        ny = max(float(np.linalg.norm(ry)), 1e-30)
        for t in tmps:
            tc = t[m_ch] if m_ch is not None else t
            tr_ = sc.to_real(tc)
            if np.min(w_real) < 0.999:
                c_t = np.linalg.solve(lhs, Qw.T @ tr_)
                rt = (tr_ - Q_use @ c_t) * w_sqrt
            else:
                rt = tr_ - Q_use @ (Q_use.T @ tr_)
            scores.append(float(np.dot(ry, rt) / (ny * max(float(np.linalg.norm(rt)), 1e-30))))
        best_i = int(np.argmax(scores))
        return angle_to_sector8(degs[best_i]), degs[best_i]

    # Evaluate 3 strategies across all 4 faults x 2 protocols x 2 pathologies
    rows_c = []
    for fname, U1f, U2f in faults:
        v1f = sc.extract_all_protocols(U1f, protos)
        v2f = sc.extract_all_protocols(U2f, protos)
        for p in s3d.PROTS:
            M = len(v2_b[p])
            m = mask_e0[p]
            e0_bad = ~m
            ddv_f = sc.calibrate_ci_complex(v1f[p], v2f[p], v1_b[p], v2_b[p])["ddv_fd_c"]
            y_f_full = sc.to_real(ddv_f)
            y_f_msk = sc.to_real(ddv_f[m])
            n2_full = n2_b[p]
            n2_msk = float(np.linalg.norm(v2_b[p][m]))

            # Strategy (a): Baseline L2 + full P_perp
            r_a = y_f_full - Q_full[p] @ (Q_full[p].T @ y_f_full)
            res_a_pct = 100.0 * float(np.linalg.norm(r_a)) / n2_full

            # Strategy (b): e0 channel masking + cleanly rebuilt masked P_perp
            r_b = y_f_msk - Q_mask[p] @ (Q_mask[p].T @ y_f_msk)
            res_b_pct = 100.0 * float(np.linalg.norm(r_b)) / n2_msk

            # Strategy (c): Huber L1/L2 robust IRLS on full channels
            r_c_raw, _, w_c = huber_irls_project(Q_full[p], y_f_full, n_iter=15, k_huber=1.345)
            w_ch = channel_weights_from_real(w_c, M)
            det_bad = w_ch < 0.5
            det_frac = float(np.mean(det_bad))
            e0_recall = float(np.sum(det_bad & e0_bad) / max(int(np.sum(e0_bad)), 1))
            e0_prec = float(np.sum(det_bad & e0_bad) / max(int(np.sum(det_bad)), 1))
            # Weighted residual norm (normalized by sqrt(sum w^2) equivalent to unit scale)
            w_sqrt = np.sqrt(w_c)
            eff_scale = float(np.sqrt(np.mean(w_c)))
            res_c_pct = 100.0 * float(np.linalg.norm(w_sqrt * r_c_raw)) / (n2_full * max(eff_scale, 1e-12))

            for cid in (cid_hem, cid_gbm):
                ddv_l = les_ddv_ctr[(p, cid)]
                y_l_full = sc.to_real(ddv_l)
                y_l_msk = sc.to_real(ddv_l[m])
                sig_none_full = 100.0 * float(np.linalg.norm(y_l_full)) / n2_full

                # (a) baseline
                rl_a = y_l_full - Q_full[p] @ (Q_full[p].T @ y_l_full)
                sig_a_pct = 100.0 * float(np.linalg.norm(rl_a)) / n2_full
                ret_a = 100.0 * sig_a_pct / max(sig_none_full, 1e-30)

                # (b) masked e0 + masked P_perp
                rl_b = y_l_msk - Q_mask[p] @ (Q_mask[p].T @ y_l_msk)
                sig_b_pct = 100.0 * float(np.linalg.norm(rl_b)) / n2_msk
                sig_b_raw = 100.0 * float(np.linalg.norm(y_l_msk)) / n2_msk
                ret_b = 100.0 * sig_b_pct / max(sig_none_full, 1e-30)

                # (c) Huber IRLS weighted lesion projection (using weights from fault+lesion check!)
                Qw = Q_full[p] * w_c[:, None]
                lhs = Qw.T @ Q_full[p] + 1e-12 * np.eye(Q_full[p].shape[1])
                cl = np.linalg.solve(lhs, Qw.T @ y_l_full)
                rl_c = y_l_full - Q_full[p] @ cl
                sig_c_pct = 100.0 * float(np.linalg.norm(w_sqrt * rl_c)) / (n2_full * max(eff_scale, 1e-12))
                ret_c = 100.0 * sig_c_pct / max(sig_none_full, 1e-30)

                # Localization check on the 3 exact NL sector lesions (fault + lesion superposition)
                s8_a, s8_b, s8_c = [], [], []
                mae_a, mae_b, mae_c = [], [], []
                for sec, deg, lcid, ddv_d in loc_test_items:
                    if lcid != cid:
                        continue
                    y_comb_full = y_f_full + sc.to_real(ddv_d[p])
                    y_comb_msk = y_f_msk + sc.to_real(ddv_d[p][m])
                    pa, da = _cosine_loc(y_comb_full, Q_full[p], np.ones_like(y_comb_full), p, cid, None)
                    pb, db = _cosine_loc(y_comb_msk, Q_mask[p], np.ones_like(y_comb_msk), p, cid, m)
                    _, _, wc_comb = huber_irls_project(Q_full[p], y_comb_full, n_iter=15, k_huber=1.345)
                    pc, dc = _cosine_loc(y_comb_full, Q_full[p], wc_comb, p, cid, None)
                    s8_a.append(float(pa == sec)); mae_a.append(circ_angle_err_deg(da, deg))
                    s8_b.append(float(pb == sec)); mae_b.append(circ_angle_err_deg(db, deg))
                    s8_c.append(float(pc == sec)); mae_c.append(circ_angle_err_deg(dc, deg))

                for strat, n_surv, res_pct, sig_pct, ret_pct, s8_l, mae_l, df_det, e0r, e0p in [
                    ("baseline_L2_pperp", M,            res_a_pct, sig_a_pct, ret_a, s8_a, mae_a, 0.0,      0.0,       0.0),
                    ("masked_e0_pperp",   int(m.sum()), res_b_pct, sig_b_pct, ret_b, s8_b, mae_b, float(np.mean(e0_bad)), 1.0, 1.0),
                    ("huber_L1L2_IRLS",   M,            res_c_pct, sig_c_pct, ret_c, s8_c, mae_c, det_frac, e0_recall, e0_prec),
                ]:
                    rows_c.append({
                        "geometry": "G2a", "protocol": p, "fault": fname, "pathology": cid,
                        "strategy": strat, "n_ch_surviving": n_surv, "n_ch_total": M,
                        "raw_fault_fdC_pct": 100.0 * float(np.linalg.norm(y_f_full)) / n2_full,
                        "res_fdC_pct": res_pct, "sig_fdC_pct": sig_pct,
                        "sar": sig_pct / max(res_pct, 1e-15),
                        "retention_pct": ret_pct,
                        "outlier_frac_detected": df_det,
                        "e0_recall": e0r, "e0_precision": e0p,
                        "loc_sec8_acc": float(np.mean(s8_l)) if s8_l else float("nan"),
                        "loc_mae_deg": float(np.mean(mae_l)) if mae_l else float("nan"),
                    })

    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(s3d.RES_DIR / "expC_faulty_electrodes.csv", index=False)
    print(f"Saved expC_faulty_electrodes.csv ({len(df_c)} rows)", flush=True)

    # (d) Global belt-angle estimation (MSF-EIT 25663555 inspired)
    # Build global rigid rotation tangent vectors dU/d(belt_deg) from D1 adjoint Jacobians
    J1_belt = np.sum(jac_d1[0], axis=0) * (np.pi / 180.0)  # dU1 / deg
    J2_belt = np.sum(jac_d1[3], axis=0) * (np.pi / 180.0)  # dU2 / deg
    belt_rows = []
    grid_deg = np.linspace(-5.0, 5.0, 1001)  # 0.01 deg resolution
    for ddeg in belt_shifts:
        U1s, U2s = belt_Us[ddeg]
        v1s = sc.extract_all_protocols(U1s, protos)
        v2s = sc.extract_all_protocols(U2s, protos)
        for p in s3d.PROTS:
            j1b = sc.extract_all_protocols(J1_belt, {p: protos[p]})[p]
            j2b = sc.extract_all_protocols(J2_belt, {p: protos[p]})[p]
            # Estimator 1: 1-step linear least-squares on U_ref (100 kHz)
            dv2_obs = v2s[p] - v2_b[p]
            dhat_uref = float(np.real(np.vdot(j2b, dv2_obs)) / max(float(np.real(np.vdot(j2b, j2b))), 1e-30))
            # Estimator 2: fdC residual minimization (exact c_i(delta_theta) search over [-5, +5] deg)
            best_deg_fdc, best_res_fdc = 0.0, 1e30
            for g in grid_deg:
                v1m = v1_b[p] + g * j1b
                v2m = v2_b[p] + g * j2b
                cm = v2m / v1m
                r_g = float(np.linalg.norm(v2s[p] - cm * v1s[p]))
                if r_g < best_res_fdc:
                    best_res_fdc = r_g
                    best_deg_fdc = float(g)

            # Residuals before and after belt-angle correction
            ddv_raw = sc.calibrate_ci_complex(v1s[p], v2s[p], v1_b[p], v2_b[p])["ddv_fd_c"]
            raw_pct = 100.0 * float(np.linalg.norm(ddv_raw)) / n2_b[p]
            uncorr_pp_pct = 100.0 * float(np.linalg.norm(sc.to_real(ddv_raw) - Q_full[p] @ (Q_full[p].T @ sc.to_real(ddv_raw)))) / n2_b[p]

            for est_name, dhat in [("Uref_100k_LS", dhat_uref), ("fdC_grid_search", best_deg_fdc)]:
                v1m = v1_b[p] + dhat * j1b
                v2m = v2_b[p] + dhat * j2b
                c_hat = v2m / v1m
                ddv_corr = v2s[p] - c_hat * v1s[p]
                corr_pct = 100.0 * float(np.linalg.norm(ddv_corr)) / n2_b[p]
                corr_pp_pct = 100.0 * float(np.linalg.norm(sc.to_real(ddv_corr) - Q_full[p] @ (Q_full[p].T @ sc.to_real(ddv_corr)))) / n2_b[p]
                sig_h_pp = 100.0 * float(np.linalg.norm(sc.to_real(les_ddv_ctr[(p, cid_hem)]) - Q_full[p] @ (Q_full[p].T @ sc.to_real(les_ddv_ctr[(p, cid_hem)])))) / n2_b[p]
                sig_g_pp = 100.0 * float(np.linalg.norm(sc.to_real(les_ddv_ctr[(p, cid_gbm)]) - Q_full[p] @ (Q_full[p].T @ sc.to_real(les_ddv_ctr[(p, cid_gbm)])))) / n2_b[p]
                belt_rows.append({
                    "geometry": "G2a", "protocol": p, "true_deg": ddeg, "estimator": est_name,
                    "est_deg": dhat, "angle_err_deg": abs(dhat - ddeg),
                    "raw_fdC_pct": raw_pct, "uncorr_pperp_fdC_pct": uncorr_pp_pct,
                    "corr_fdC_pct": corr_pct, "corr_pperp_fdC_pct": corr_pp_pct,
                    "uncorr_sar_hem30c": sig_h_pp / max(uncorr_pp_pct, 1e-15),
                    "corr_sar_hem30c": sig_h_pp / max(corr_pp_pct, 1e-15),
                    "corr_sar_gbm30c": sig_g_pp / max(corr_pp_pct, 1e-15),
                })
    df_belt = pd.DataFrame(belt_rows)
    df_belt.to_csv(s3d.RES_DIR / "expC_belt_angle_est.csv", index=False)
    print(f"Saved expC_belt_angle_est.csv ({len(df_belt)} rows)", flush=True)

    return df_c, df_belt, {"n_loc_items": len(loc_test_items), "e0_surviving": {p: int(mask_e0[p].sum()) for p in s3d.PROTS}}


def run_exp_d(grid, diel, s2, protos, base_store, pert_store, extra_pert, test_store) -> Tuple[pd.DataFrame, Dict]:
    print("\n=== STEP 2B: EXP D — TRUE ADDITIVE CORRELATED DRIFT & K=8 TEMPORAL-FREQ SHRINKAGE (0 SOLVES) ===", flush=True)
    rng = np.random.default_rng(s3d.SEED + 777)
    b_d1 = s3d.load_base_dict(base_store, grid, diel, "D1_matched", "G2a")
    v1_d1 = sc.extract_all_protocols(b_d1["U1"], protos)
    v2_d1 = sc.extract_all_protocols(b_d1["U2"], protos)
    n2_d1 = {p: float(np.linalg.norm(v2_d1[p])) for p in s3d.PROTS}

    # Build D1 projector J_pos_plus_zprop (r=48) matching stage3c_loc_stress
    projs_ext, _ = lsc.build_d1_projectors_extended(grid, diel, protos, "G2a", b_d1, prots=s3d.PROTS)
    Q_d1 = {p: projs_ext[p]["hard"]["J_pos_plus_zprop"] for p in s3d.PROTS}

    # Load test_ID (N=36) & test_OOD (N=18) meta and exact nonlinear vectors
    meta_df = pd.read_csv(s3d.PRIOR_TEST_META_CSV)
    id_df = meta_df[meta_df["split"] == "test_ID"].reset_index(drop=True)
    ood_df = meta_df[meta_df["split"] == "test_OOD"].reset_index(drop=True)

    # Load cached exact nonlinear healthy/null jitter draws (tang025 + ax05, d0..d4)
    def _load_null_ddvs(conds: List[str], p: str) -> np.ndarray:
        out = []
        for cond in conds:
            vb1 = sc.extract_all_protocols(base_store[f"G2a_{cond}_U1"], {p: protos[p]})[p]
            vb2 = sc.extract_all_protocols(base_store[f"G2a_{cond}_U2"], {p: protos[p]})[p]
            n2c = float(np.linalg.norm(vb2))
            for pfx in ("tang025", "ax05"):
                for di in range(5):
                    k1, k2 = f"G2a_{cond}_{pfx}_d{di}_U1", f"G2a_{cond}_{pfx}_d{di}_U2"
                    src = pert_store if k1 in pert_store else extra_pert
                    if k1 in src and k2 in src:
                        v1j = sc.extract_all_protocols(src[k1], {p: protos[p]})[p]
                        v2j = sc.extract_all_protocols(src[k2], {p: protos[p]})[p]
                        out.append(sc.calibrate_ci_complex(v1j, v2j, vb1, vb2)["ddv_fd_c"] / n2c)
        return np.array(out, dtype=np.complex128)

    def _load_split_ddvs(df_sp: pd.DataFrame, split_name: str, p: str) -> np.ndarray:
        out = []
        for _, row in df_sp.iterrows():
            cond = str(row["condition"])
            idx = int(row["test_idx"])
            vb1 = sc.extract_all_protocols(base_store[f"G2a_{cond}_U1"], {p: protos[p]})[p]
            vb2 = sc.extract_all_protocols(base_store[f"G2a_{cond}_U2"], {p: protos[p]})[p]
            n2c = float(np.linalg.norm(vb2))
            v1t = sc.extract_all_protocols(test_store[f"G2a_{split_name}_{idx}_{cond}_U1"], {p: protos[p]})[p]
            v2t = sc.extract_all_protocols(test_store[f"G2a_{split_name}_{idx}_{cond}_U2"], {p: protos[p]})[p]
            out.append(sc.calibrate_ci_complex(v1t, v2t, vb1, vb2)["ddv_fd_c"] / n2c)
        return np.array(out, dtype=np.complex128)

    # Fast D1 MW-Born training dictionary (N_train=800) for clean leak-free 2-class & sector8 classifiers
    bm = lsc.BrainAdjointModel(grid, b_d1["gam1"], b_d1["gam2"], b_d1["X1"], b_d1["X2"], protos, s3d.PROTS)
    all_cases, lit_meta = sc.load_target_cases()
    # Need full 15 cases for sample_pathology_params — reuse stage3c_loc_stress step2 helper!
    sys.path.insert(0, str(s3d.REPO_DIR / "eit_audit" / "stage3c_loc_stress" / "scripts"))
    import step2_expB_and_C as s2bc  # noqa: E402
    cases_15, meta_15 = lsc.sc.load_all_15_cases()
    cases_15_map = {c.case_id: c for c in cases_15}
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)

    N_TR = 800
    rng_tr = np.random.default_rng(s3d.SEED + 101)
    tr_meta = []
    tr_raw = {p: np.zeros((N_TR, len(v2_d1[p])), dtype=np.complex128) for p in s3d.PROTS}
    for i in range(N_TR):
        cls = PATH_LIST[i % 3]
        tier = "deep_small" if (i // 3) % 2 == 0 else "mid_periph"
        sec = (i // 6) % 8
        sp_info = s2bc.sample_valid_sphere(rng_tr, bm, center_xy, tier, target_sector=sec)
        pp = s2bc.sample_pathology_params(rng_tr, cls, diel, cases_15_map, meta_15)
        g1_i = sc.admittivity(pp["sigma_f1"], pp["eps_r_f1"], diel["f1_hz"], diel["eps0"])
        g2_i = sc.admittivity(pp["sigma_f2"], pp["eps_r_f2"], diel["f2_hz"], diel["eps0"])
        dv1, dv2 = s2bc.mw_born_predict(bm, sp_info["b_idx"], g1_i, g2_i)
        for p in s3d.PROTS:
            cb = v2_d1[p] / v1_d1[p]
            tr_raw[p][i] = (dv2[p] - cb * dv1[p]) / n2_d1[p]
        tr_meta.append((cls, PATH_TO_BIN[cls], sp_info["sector8"]))
    y_tr_bin = np.array([m[1] for m in tr_meta], dtype=np.int64)
    y_tr_sec = np.array([m[2] for m in tr_meta], dtype=np.int64)
    print(f"  Built D1 MW-Born train dict (N={N_TR}) for clean Exp D evaluation.", flush=True)

    # Fit leak-free unit-norm LogReg classifiers on projected D1 train vectors at SNR_white=75 & 70 dB
    # (and evaluate fixed classifiers across all drift levels alpha=0..4x — zero test leakage!)
    def _build_drift_basis(M: int, mode: str) -> np.ndarray:
        """Return unit-RMS spatial drift mode u (M,) real."""
        if mode == "uniform_cm":
            u = np.ones(M, dtype=np.float64)
        elif mode == "smooth_dipole_drift":
            # Mix of uniform CM + slow sinusoidal spatial dipole mode to match 19934632 mean_r ~ +0.74..+0.83
            ph = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
            u = 0.85 + 0.35 * np.cos(ph) + 0.25 * np.sin(ph)
        else:
            raise ValueError(mode)
        u = u / np.sqrt(np.mean(u ** 2))
        return u

    def _apply_denoise(ddv_cplx: np.ndarray, method: str, u_ref_mode: np.ndarray | None = None, is_k8: bool = False) -> np.ndarray:
        """Apply drift removal to (N, M) complex ddv array (or (N, K, M) for K=8 ramp)."""
        if method == "raw":
            return ddv_cplx
        if method == "cm_rem":
            # Per-frame channel mean subtraction (separately on Re & Im)
            return ddv_cplx - np.mean(ddv_cplx, axis=-1, keepdims=True)
        if method == "rank1_detrend":
            if is_k8:
                # Temporal linear detrend across k=0..K-1 per channel (echoing 24091408)
                # ddv_cplx shape: (N, K, M) -> fit slope*t + intercept, keep mean/intercept at t=0?
                # Wait: signal is CONSTANT across k=0..K-1 while drift ramps alpha*(k/(K-1))*u!
                # Fitting y(t) = a + b*t recovers intercept a (TRUE signal at t=0 without drift bias!).
                K = ddv_cplx.shape[1]
                t = np.linspace(0.0, 1.0, K)
                tc = t - t.mean()
                denom = float(np.sum(tc ** 2))
                y_mean = np.mean(ddv_cplx, axis=1)              # (N, M)
                slope = np.sum(ddv_cplx * tc[None, :, None], axis=1) / denom
                intercept = y_mean - slope * t.mean()            # (N, M) = drift-free estimate at t=0!
                return intercept
            # Single-frame rank-1 spatial drift shrinkage (estimated from independent K=8 drift-only calibration or known drift axis u_ref_mode)
            assert u_ref_mode is not None
            u = u_ref_mode / np.linalg.norm(u_ref_mode)
            # Complex projection perpendicular to spatial drift axis u: x - <x, u> u
            proj = (ddv_cplx @ u)[:, None] * u[None, :]
            return ddv_cplx - proj
        raise ValueError(method)

    def _project_batch(ddv_cplx: np.ndarray, Q: np.ndarray) -> np.ndarray:
        Y = np.hstack([np.real(ddv_cplx), np.imag(ddv_cplx)])
        return Y - (Y @ Q) @ Q.T

    ALPHAS = (0.0, 0.5, 1.0, 2.0, 4.0)
    SNRS_WHITE = (75.0, 70.0)
    DRIFT_MODES = ("uniform_cm", "smooth_dipole_drift", "multi_frame_K8_ramp")
    METHODS = ("raw", "cm_rem", "rank1_detrend")
    N_MC = 25

    rows_d = []
    emp_corr_log = {}

    for p in s3d.PROTS:
        Q = Q_d1[p]
        M = len(v2_d1[p])
        X_tr_p = _project_batch(tr_raw[p], Q)
        # Train unit-norm LogReg models on clean D1 MW-Born (aug with tiny white noise matched to SNR=75 dB)
        sig75 = (10.0 ** (-75.0 / 20.0)) / np.sqrt(M)
        nr_tr = rng.normal(0.0, sig75 / np.sqrt(2.0), size=(N_TR, M)) + 1j * rng.normal(0.0, sig75 / np.sqrt(2.0), size=(N_TR, M))
        X_tr_n = _project_batch(tr_raw[p] + nr_tr, Q)
        norms_tr = np.maximum(np.linalg.norm(X_tr_n, axis=1, keepdims=True), 1e-15)
        X_tr_u = X_tr_n / norms_tr
        clf_bin = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr_u, y_tr_bin)
        clf_sec = LogisticRegression(C=1.0, max_iter=1000).fit(X_tr_u, y_tr_sec)

        null_id = _load_null_ddvs(["D1_matched"], p)
        null_ood = _load_null_ddvs(["D2_spongiosa", "skull_0.5x", "ring_z_plus4mm"], p)
        les_id = _load_split_ddvs(id_df, "test_ID", p)
        les_ood = _load_split_ddvs(ood_df, "test_OOD", p)
        y_id_bin = np.array([PATH_TO_BIN[str(x)] for x in id_df["pathology"]], dtype=np.int64)
        y_id_sec = np.array(id_df["sector8"], dtype=np.int64)
        y_ood_bin = np.array([PATH_TO_BIN[str(x)] for x in ood_df["pathology"]], dtype=np.int64)
        y_ood_sec = np.array(ood_df["sector8"], dtype=np.int64)

        # Verify empirical mean inter-channel correlation of smooth_dipole_drift + white noise @ alpha=2.0
        u_cm = _build_drift_basis(M, "uniform_cm")
        u_dip = _build_drift_basis(M, "smooth_dipole_drift")
        for dm, u_vec in [("uniform_cm", u_cm), ("smooth_dipole_drift", u_dip)]:
            # 200 draws of noise matrix -> compute mean off-diagonal correlation across channels
            nw_t = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(200, M))
            c_t = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(200, 1))
            n_comb = nw_t + 2.0 * c_t * u_vec[None, :]
            corr_m = np.corrcoef(n_comb, rowvar=False)
            off_d = corr_m[~np.eye(M, dtype=bool)]
            emp_corr_log[f"{p}_{dm}_alpha2"] = round(float(np.mean(off_d)), 4)
            # Also check alpha=4.0
            n_comb4 = nw_t + 4.0 * c_t * u_vec[None, :]
            corr_m4 = np.corrcoef(n_comb4, rowvar=False)
            emp_corr_log[f"{p}_{dm}_alpha4"] = round(float(np.mean(corr_m4[~np.eye(M, dtype=bool)])), 4)

        for snr_w in SNRS_WHITE:
            # Per-channel complex white noise std (total variance = sig_w^2, Re/Im each sig_w^2/2)
            sig_w = (10.0 ** (-snr_w / 20.0)) / np.sqrt(M)
            for dmode in DRIFT_MODES:
                u_vec = u_cm if dmode == "uniform_cm" else u_dip
                is_k8 = (dmode == "multi_frame_K8_ramp")
                for alpha in ALPHAS:
                    # Generate MC noise realizations ONCE per (p, snr_w, dmode, alpha) so raw/cm/rank1 see IDENTICAL noise!
                    # Independent K=8 calibration sample of drift+white to estimate leading spatial drift vector blindly for single-frame rank1_detrend
                    if is_k8:
                        K = 8
                        # For K=8 white-noise-averaged baseline at alpha=0, variance drops by K=8 -> use sig_w_k = sig_w * sqrt(K)
                        # so alpha=0 single-window K=8 average matches the EXACT same SNR_white!
                        sig_wk = sig_w * np.sqrt(K)
                        t_ramp = np.linspace(0.0, 1.0, K)
                        # Wait: signal is constant across K, drift ramps 0 -> alpha*sig_wk*u_vec (with random per-series sign/phase)
                        def _gen_noise(n_samp):
                            nw = (rng.normal(0.0, sig_wk / np.sqrt(2.0), size=(n_samp, K, M))
                                  + 1j * rng.normal(0.0, sig_wk / np.sqrt(2.0), size=(n_samp, K, M)))
                            c_r = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samp, 1, 1))
                            c_i = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samp, 1, 1))
                            dr = alpha * sig_wk * (c_r + 1j * c_i) * t_ramp[None, :, None] * u_vec[None, None, :]
                            return nw + dr
                        u_est = None
                    else:
                        def _gen_noise(n_samp):
                            nw = (rng.normal(0.0, sig_w / np.sqrt(2.0), size=(n_samp, M))
                                  + 1j * rng.normal(0.0, sig_w / np.sqrt(2.0), size=(n_samp, M)))
                            c_r = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samp, 1))
                            c_i = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samp, 1))
                            dr = alpha * sig_w * (c_r + 1j * c_i) * u_vec[None, :]
                            return nw + dr
                        # Blind rank-1 SVD estimate of leading spatial drift axis from a short drift-only burst (K_cal=16)
                        if alpha > 0.0:
                            cal_n = _gen_noise(16)
                            _, _, vh = np.linalg.svd(np.vstack([np.real(cal_n), np.imag(cal_n)]), full_matrices=False)
                            u_est = vh[0].astype(np.float64)
                        else:
                            # At alpha=0, rank-1 SVD estimates a random noise direction; still pass it cleanly for fair check!
                            cal_n = _gen_noise(16)
                            _, _, vh = np.linalg.svd(np.vstack([np.real(cal_n), np.imag(cal_n)]), full_matrices=False)
                            u_est = vh[0].astype(np.float64)

                    for split_name, les_arr, null_arr, y_bin, y_sec in [
                        ("test_ID", les_id, null_id, y_id_bin, y_id_sec),
                        ("test_OOD", les_ood, null_ood, y_ood_bin, y_ood_sec),
                    ]:
                        # Tile N_MC times
                        L_n = np.tile(les_arr, (N_MC, 1))
                        N_n = np.tile(null_arr, (N_MC, 1))
                        if is_k8:
                            noise_L = _gen_noise(len(L_n))
                            noise_N = _gen_noise(len(N_n))
                            L_obs = L_n[:, None, :] + noise_L
                            N_obs = N_n[:, None, :] + noise_N
                        else:
                            L_obs = L_n + _gen_noise(len(L_n))
                            N_obs = N_n + _gen_noise(len(N_n))
                        yb_t = np.tile(y_bin, N_MC)
                        ys_t = np.tile(y_sec, N_MC)

                        for meth in METHODS:
                            if is_k8 and meth != "rank1_detrend":
                                # Simple frame average over K=8 (then optional cm_rem)
                                Ld = _apply_denoise(np.mean(L_obs, axis=1), meth, u_est, is_k8=False)
                                Nd = _apply_denoise(np.mean(N_obs, axis=1), meth, u_est, is_k8=False)
                            else:
                                Ld = _apply_denoise(L_obs, meth, u_est, is_k8=is_k8)
                                Nd = _apply_denoise(N_obs, meth, u_est, is_k8=is_k8)
                            # Apply D1 P_perp
                            XL = _project_batch(Ld, Q)
                            XN = _project_batch(Nd, Q)
                            sL = np.linalg.norm(XL, axis=1)
                            sN = np.linalg.norm(XN, axis=1)
                            y_det = np.concatenate([np.zeros(len(sN)), np.ones(len(sL))])
                            scores = np.concatenate([sN, sL])
                            auroc = float(roc_auc_score(y_det, scores))
                            th95 = float(np.quantile(sN, 0.95))
                            r95 = float(np.mean(sL >= th95))

                            # 2-class & sector8 on unit-normalized vectors
                            XL_u = XL / np.maximum(sL[:, None], 1e-15)
                            pb = clf_bin.predict(XL_u)
                            ps = clf_sec.predict(XL_u)
                            rec0 = float(np.mean(pb[yb_t == 0] == 0))
                            rec1 = float(np.mean(pb[yb_t == 1] == 1))
                            bal2 = 0.5 * (rec0 + rec1)
                            s8 = float(np.mean(ps == ys_t))

                            rows_d.append({
                                "geometry": "G2a", "protocol": p, "split": split_name,
                                "snr_white_dB": snr_w, "drift_mode": dmode,
                                "alpha_sigma_w": alpha, "method": meth,
                                "auroc": auroc, "r_at_spec95": r95,
                                "bal_acc_2cls": bal2, "sector8_acc": s8,
                                "null_rms_pct": 100.0 * float(np.sqrt(np.mean(sN ** 2))),
                                "les_rms_pct": 100.0 * float(np.sqrt(np.mean(sL ** 2))),
                            })

    df_d = pd.DataFrame(rows_d)
    df_d.to_csv(s3d.RES_DIR / "expD_additive_drift.csv", index=False)
    print(f"Saved expD_additive_drift.csv ({len(df_d)} rows)", flush=True)
    print(f"  Empirical mean off-diag corr check: {emp_corr_log}", flush=True)
    return df_d, {"emp_corr_log": emp_corr_log, "n_train_mw_born": N_TR, "n_mc": N_MC}


def main():
    t0 = time.perf_counter()
    s3d.ensure_dirs()
    tr = s3d.make_solver_tracker()

    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, _ = sc.load_target_cases()
    protos = sc.build_protocols(s3d.PROTS)
    base_store = s3d.load_cache_dict(s3d.PRIOR_BASE_CACHE)
    pert_store = s3d.load_cache_dict(s3d.PRIOR_PERT_CACHE)
    extra_pert = s3d.load_cache_dict(s3d.PRIOR_EXTRA_PERT_CACHE)
    ctr_store = s3d.load_cache_dict(s3d.PRIOR_CTR_CACHE)
    test_store = s3d.load_cache_dict(s3d.PRIOR_TEST_CACHE)
    new_cache = s3d.load_cache_dict(s3d.NEW_CACHE)

    df_c, df_belt, meta_c = run_exp_c(grid, diel, s2, cases, protos, base_store, ctr_store, new_cache, tr)
    df_d, meta_d = run_exp_d(grid, diel, s2, protos, base_store, pert_store, extra_pert, test_store)

    meta = {
        "expC": meta_c,
        "expD": meta_d,
        "solver_stats": tr,
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    (s3d.RES_DIR / "expC_expD_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDONE Step 2 in {meta['wall_time_s']:.1f}s | solves={tr['n_solves']} fallbacks={tr['n_fallbacks']} "
          f"max_res={tr['max_rel_res']:.2e}", flush=True)


if __name__ == "__main__":
    main()
