"""Experiments 1 & 2 for Stage 3B-Explore-CEM-Anatomical.

Exp 1: Static uniform z_l, dynamic 1-el / 2-el loose-contact swings, channel-masking
       rescue (including passive electrode shunting residual!), and outer scalp sweat drift.
Exp 2: 4-Layer Anatomical Elliptical Cranial Head (Scalp+Skull+CSF+Brain, a=0.095, b=0.081)
       vs 3-layer (+CSF) vs 2-layer (Skull+Brain) dual-shunting attenuation and
       independent-mesh localization (head_coarse -> head_fine) comparing Ridge vs GN_Tikhonov_abs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"
sys.path.insert(0, str(SCRIPT_DIR))

from cem_fem import (
    CEMForward,
    CEMMesh,
    SIGMA_BRAIN,
    SIGMA_CSF,
    SIGMA_EDEMA,
    SIGMA_EXT,
    SIGMA_SCALP,
    SIGMA_SKULL,
    SIGMA_TUMOR,
    add_inclusion,
    angle_to_sector8,
    angular_err_deg,
    build_cem_protocols,
    build_disk_mesh,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
    touching_electrode_mask,
)

SEED = 42


def rel_shift_pct(v_pert: np.ndarray, v_ref: np.ndarray) -> float:
    return float(100.0 * np.linalg.norm(v_pert - v_ref) / np.linalg.norm(v_ref))


def add_awgn(v: np.ndarray, v_ref_norm: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Stage 2A/2B AWGN convention: E[||noise||_2] ~ ||v_ref||_2 * 10^(-SNR/20)."""
    m = v.shape[1]
    sigma_ch = (v_ref_norm * (10.0 ** (-snr_db / 20.0))) / np.sqrt(float(m))
    return v + rng.normal(0.0, 1.0, size=v.shape) * sigma_ch[:, None]


def run_exp1(protos: Dict[str, np.ndarray], log) -> Dict:
    t0 = time.perf_counter()
    log("\n================ EXPERIMENT 1: CONTACT IMPEDANCE & SWEAT SHUNTING ================")
    ext_m = build_disk_mesh(radius=0.060, n_rings=12, n_per_period=8, edges_per_el=2)
    head_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False)
    fwd_ext = CEMForward(ext_m)
    fwd_hc = CEMForward(head_c)

    sig_ext_bg = np.full(ext_m.n_tri, SIGMA_EXT)
    sig_ext_tum = add_inclusion(sig_ext_bg, ext_m, cx=0.45 * 0.060, cy=0.0, r_inc=0.008, sigma_inc=0.50)

    sig_h4_bg = head_conductivity(head_c, "4layer")
    # Tumor at r_norm = 0.45 along +x (directly behind electrode e0!)
    sig_h4_tum_near = add_inclusion(sig_h4_bg, head_c, cx=0.45 * 0.095, cy=0.0, r_inc=0.010, sigma_inc=SIGMA_TUMOR, region_mask=0)
    # Tumor at r_norm = 0.45 along -x (opposite side, behind electrode e8)
    sig_h4_tum_opp = add_inclusion(sig_h4_bg, head_c, cx=-0.45 * 0.095, cy=0.0, r_inc=0.010, sigma_inc=SIGMA_TUMOR, region_mask=0)

    # 1A. Static uniform z_l sweep
    z_grid = [1e-4, 1e-3, 1e-2, 0.1, 1.0]
    static_rows = []
    for mode_name, fwd, s_bg, s_tum in [
        ("extremity", fwd_ext, sig_ext_bg, sig_ext_tum),
        ("cranial_4layer", fwd_hc, sig_h4_bg, sig_h4_tum_near),
    ]:
        _, U_base, _ = fwd.solve_basis(s_bg, z_grid[0])
        base_norms = {pn: float(np.linalg.norm(extract_voltages(U_base, p))) for pn, p in protos.items()}
        for z_val in z_grid:
            _, U_bg, _ = fwd.solve_basis(s_bg, z_val)
            _, U_tm, _ = fwd.solve_basis(s_tum, z_val)
            for pn in ["adj_d1", "skip3_d4", "opp_unique"]:
                v_bg = extract_voltages(U_bg, protos[pn])
                v_tm = extract_voltages(U_tm, protos[pn])
                static_rows.append({
                    "mode": mode_name,
                    "protocol": pn,
                    "z_ohm_m2": z_val,
                    "u_norm_ratio_vs_1e4": float(np.linalg.norm(v_bg) / base_norms[pn]),
                    "dv_abs_norm": float(np.linalg.norm(v_tm - v_bg)),
                    "tumor_rel_shift_pct": rel_shift_pct(v_tm, v_bg),
                })
    df_static = pd.DataFrame(static_rows)
    df_static.to_csv(RES_DIR / "exp1a_static_zl_sweep.csv", index=False)
    log("\n--- 1A. Static Uniform z_l Sweep (cranial_4layer, skip3_d4 & adj_d1) ---")
    sub = df_static[(df_static["mode"] == "cranial_4layer") & (df_static["protocol"].isin(["adj_d1", "skip3_d4"]))]
    log(sub.to_string(index=False))

    # 1B. Dynamic loose/dry contact swings (nominal z_0 = 0.01 Ohm*m^2)
    z0 = 0.01
    swing_cases = [
        ("1el_e0", [0], 1.1),
        ("1el_e0", [0], 1.25),
        ("1el_e0", [0], 1.5),
        ("1el_e0", [0], 2.0),
        ("1el_e0", [0], 5.0),
        ("1el_e0", [0], 20.0),
        ("2el_e0e1", [0, 1], 1.5),
        ("2el_e0e1", [0, 1], 5.0),
    ]
    swing_rows = []
    for mode_name, fwd, s_bg, s_tum_near, s_tum_opp in [
        ("extremity", fwd_ext, sig_ext_bg, sig_ext_tum, add_inclusion(sig_ext_bg, ext_m, -0.45 * 0.060, 0.0, 0.008, 0.50)),
        ("cranial_4layer", fwd_hc, sig_h4_bg, sig_h4_tum_near, sig_h4_tum_opp),
    ]:
        _, U_ref, _ = fwd.solve_basis(s_bg, z0)
        _, U_tnear_ref, _ = fwd.solve_basis(s_tum_near, z0)
        _, U_topp_ref, _ = fwd.solve_basis(s_tum_opp, z0)
        for case_name, bad_els, mult in swing_cases:
            z_bad = np.full(16, z0, dtype=np.float64)
            for e in bad_els:
                z_bad[e] = z0 * mult
            _, U_bad_norm, _ = fwd.solve_basis(s_bg, z_bad)
            _, U_bad_tnear, _ = fwd.solve_basis(s_tum_near, z_bad)
            for pn in ["adj_d1", "skip3_d4", "opp_unique"]:
                pairs = protos[pn]
                mask = touching_electrode_mask(pairs, bad_els)
                v_ref = extract_voltages(U_ref, pairs)
                v_bad = extract_voltages(U_bad_norm, pairs)
                v_tn = extract_voltages(U_tnear_ref, pairs)
                v_to = extract_voltages(U_topp_ref, pairs)
                v_btn = extract_voltages(U_bad_tnear, pairs)

                # Unmasked shifts
                false_unmask = rel_shift_pct(v_bad, v_ref)
                tum_near_unmask = rel_shift_pct(v_tn, v_ref)
                tum_opp_unmask = rel_shift_pct(v_to, v_ref)

                # Masked shifts (zero out channels touching bad_els)
                false_mask = rel_shift_pct(v_bad[mask], v_ref[mask])
                tum_near_mask = rel_shift_pct(v_tn[mask], v_ref[mask])
                tum_opp_mask = rel_shift_pct(v_to[mask], v_ref[mask])
                tum_plus_bad_mask = rel_shift_pct(v_btn[mask], v_ref[mask])

                # Also compute pure channel-wise max|dV|/||V_ref||_2 for intuition
                swing_rows.append({
                    "mode": mode_name,
                    "case": case_name,
                    "n_bad_el": len(bad_els),
                    "z_mult": mult,
                    "protocol": pn,
                    "ch_total": int(len(pairs)),
                    "ch_kept": int(mask.sum()),
                    "ch_kept_frac": float(mask.mean()),
                    "false_shift_unmasked_pct": false_unmask,
                    "false_shift_masked_pct": false_mask,
                    "tumor_near_unmasked_pct": tum_near_unmask,
                    "tumor_near_masked_pct": tum_near_mask,
                    "tumor_opp_masked_pct": tum_opp_mask,
                    "tumor_near_plus_bad_masked_pct": tum_plus_bad_mask,
                    "sar_near_unmasked": float(tum_near_unmask / max(false_unmask, 1e-12)),
                    "sar_near_masked": float(tum_near_mask / max(false_mask, 1e-12)),
                })
    df_swing = pd.DataFrame(swing_rows)
    df_swing.to_csv(RES_DIR / "exp1b_dynamic_zl_swings.csv", index=False)
    log("\n--- 1B. Dynamic Loose Contact Swings (z_0 = 0.01 Ohm*m^2, cranial_4layer) ---")
    cols_show = ["case", "z_mult", "protocol", "ch_kept", "false_shift_unmasked_pct", "false_shift_masked_pct", "tumor_near_masked_pct", "sar_near_masked"]
    log(df_swing[(df_swing["mode"] == "cranial_4layer") & (df_swing["z_mult"].isin([1.5, 5.0, 20.0]))][cols_show].to_string(index=False))

    # 1C. Outer scalp sweat/gel shunting (head_coarse 4-layer)
    sweat_rows = []
    _, U_nom_bg, _ = fwd_hc.solve_basis(head_conductivity(head_c, "4layer", sigma_scalp=0.33), z0)
    _, U_nom_tm, _ = fwd_hc.solve_basis(
        add_inclusion(head_conductivity(head_c, "4layer", sigma_scalp=0.33), head_c, 0.45 * 0.095, 0.0, 0.010, SIGMA_TUMOR, region_mask=0),
        z0,
    )
    for sc_val in [0.33, 0.66, 1.65]:
        s_sc_bg = head_conductivity(head_c, "4layer", sigma_scalp=sc_val)
        s_sc_tm = add_inclusion(s_sc_bg, head_c, 0.45 * 0.095, 0.0, 0.010, SIGMA_TUMOR, region_mask=0)
        _, U_sc_bg, _ = fwd_hc.solve_basis(s_sc_bg, z0)
        _, U_sc_tm, _ = fwd_hc.solve_basis(s_sc_tm, z0)
        for pn in ["adj_d1", "skip3_d4", "skip5_d6", "opp_unique", "hybrid_full"]:
            pairs = protos[pn]
            v_nom = extract_voltages(U_nom_bg, pairs)
            v_sc_bg = extract_voltages(U_sc_bg, pairs)
            v_sc_tm = extract_voltages(U_sc_tm, pairs)
            v_nom_tm = extract_voltages(U_nom_tm, pairs)
            sweat_rows.append({
                "sigma_scalp": sc_val,
                "scalp_mult": sc_val / 0.33,
                "protocol": pn,
                "uncalibrated_normal_drift_pct": rel_shift_pct(v_sc_bg, v_nom),
                "uncalibrated_tumor_shift_pct": rel_shift_pct(v_sc_tm, v_nom),
                "calibrated_tumor_shift_pct": rel_shift_pct(v_sc_tm, v_sc_bg),
                "tumor_atten_vs_nom_scalp": float(rel_shift_pct(v_sc_tm, v_sc_bg) / rel_shift_pct(v_nom_tm, v_nom)),
                "u_norm_ratio_vs_nom": float(np.linalg.norm(v_sc_bg) / np.linalg.norm(v_nom)),
            })
    df_sweat = pd.DataFrame(sweat_rows)
    df_sweat.to_csv(RES_DIR / "exp1c_scalp_sweat_shunting.csv", index=False)
    log("\n--- 1C. Outer Scalp Sweat/Gel Shunting (sigma_scalp: 0.33 -> 0.66 -> 1.65 S/m) ---")
    log(df_sweat[df_sweat["protocol"].isin(["adj_d1", "skip3_d4", "skip5_d6", "opp_unique"])].to_string(index=False))

    # Also test quick localization survival on extremity with 1-el loose contact masked (skip3_d4 vs adj_d1)
    log(f"Exp 1 finished in {time.perf_counter() - t0:.2f} s")
    return {
        "static_zl_rows": len(df_static),
        "swing_rows": len(df_swing),
        "sweat_rows": len(df_sweat),
    }


def _sample_brain_anomalies(
    rng: np.random.Generator,
    mesh: CEMMesh,
    n_samples: int,
    r_center_min: float = 0.12,
    r_center_max: float = 0.56,
    r_inc_min_norm: float = 0.06,
    r_inc_max_norm: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample brain inclusions inside normalized elliptical brain (r_norm <= 0.72).

    Returns (cx_phys, cy_phys, r_inc_phys, sigma_inc) plus kind via sigma_inc <= 0.20 (edema).
    """
    r_eff = np.sqrt(mesh.a * mesh.b)
    cx = np.zeros(n_samples)
    cy = np.zeros(n_samples)
    ri = np.zeros(n_samples)
    si = np.zeros(n_samples)
    for k in range(n_samples):
        th = rng.uniform(0.0, 2.0 * np.pi)
        r_inc_n = rng.uniform(r_inc_min_norm, r_inc_max_norm)
        # Ensure whole inclusion fits comfortably inside brain (r_norm <= 0.70)
        r_max_eff = min(r_center_max, 0.70 - r_inc_n)
        # Area-uniform radial sampling
        r_c = np.sqrt(rng.uniform(r_center_min ** 2, r_max_eff ** 2))
        cx[k] = r_c * mesh.a * np.cos(th)
        cy[k] = r_c * mesh.b * np.sin(th)
        ri[k] = r_inc_n * r_eff
        if k % 2 == 0:
            si[k] = rng.uniform(0.118, 0.160)  # edema
        else:
            si[k] = rng.uniform(0.250, 0.500)  # tumor
    return cx, cy, ri, si


def _build_gn_tikhonov_projector(
    fwd: CEMForward,
    sigma_bg: np.ndarray,
    z0: float,
    pairs: np.ndarray,
    roi_mask: np.ndarray,
    lam_rel: float,
) -> np.ndarray:
    """Compute one-step exact adjoint Tikhonov reconstruction matrix R = J^T (J J^T + lam I)^-1."""
    phi_b, _, _ = fwd.solve_basis(sigma_bg, z0)
    J_full = fwd.compute_jacobian(phi_b, pairs)
    J = J_full[:, roi_mask]  # (M, N_roi)
    JJT = J @ J.T
    tr_mean = float(np.trace(JJT)) / JJT.shape[0]
    lam = lam_rel * tr_mean
    # Solve (JJT + lam I) X = J -> R = X^T of shape (N_roi, M)
    X = np.linalg.solve(JJT + lam * np.eye(JJT.shape[0]), J)
    return X.T  # (N_roi, M)


def _gn_centroid_xy_norm(
    R_mat: np.ndarray,
    dV: np.ndarray,
    roi_xy_norm: np.ndarray,
    thresh_frac: float = 0.5,
    power: float = 2.0,
) -> np.ndarray:
    """Predict normalized elliptical coordinates (x/a, y/b) via thresholded |dsigma| centroid."""
    ds = np.abs(R_mat @ dV.T)  # (N_roi, N_samp)
    mx = np.max(ds, axis=0, keepdims=True)
    mx = np.where(mx > 0, mx, 1.0)
    w = np.where(ds >= thresh_frac * mx, ds ** power, 0.0)
    w_sum = np.sum(w, axis=0)
    # Fallback to argmax if empty
    bad = w_sum <= 0.0
    if np.any(bad):
        idx = np.argmax(ds[:, bad], axis=0)
        w[:, bad] = 0.0
        w[idx, bad] = 1.0
        w_sum[bad] = 1.0
    w_norm = w / w_sum[None, :]
    pred_x = roi_xy_norm[:, 0] @ w_norm
    pred_y = roi_xy_norm[:, 1] @ w_norm
    return np.stack([pred_x, pred_y], axis=1)


def _eval_loc(pred_xy: np.ndarray, true_xy: np.ndarray) -> Dict[str, float]:
    err_vec = np.linalg.norm(pred_xy - true_xy, axis=1)
    r_true = np.linalg.norm(true_xy, axis=1)
    r_pred = np.linalg.norm(pred_xy, axis=1)
    ang = angular_err_deg(pred_xy, true_xy)
    s8_t = np.array([angle_to_sector8(x, y) for x, y in true_xy])
    s8_p = np.array([angle_to_sector8(x, y) for x, y in pred_xy])
    # OLS slope of r_pred vs r_true
    slope = float(np.polyfit(r_true, r_pred, 1)[0])
    # Ring breakdown (brain spans 0..0.72 -> deep <=0.28, mid 0.28..0.44, shallow >0.44)
    m_deep = r_true <= 0.28
    m_mid = (r_true > 0.28) & (r_true <= 0.44)
    m_shal = r_true > 0.44
    return {
        "pe_r_mean": float(np.mean(err_vec)),
        "pe_r_median": float(np.median(err_vec)),
        "pe_r_deep": float(np.mean(err_vec[m_deep])) if np.any(m_deep) else float("nan"),
        "pe_r_mid": float(np.mean(err_vec[m_mid])) if np.any(m_mid) else float("nan"),
        "pe_r_shallow": float(np.mean(err_vec[m_shal])) if np.any(m_shal) else float("nan"),
        "abs_dr_mean": float(np.mean(np.abs(r_pred - r_true))),
        "ang_err_mean_deg": float(np.mean(ang)),
        "ang_err_med_deg": float(np.median(ang)),
        "s8_acc": float(np.mean(s8_p == s8_t)),
        "r_bias_slope": slope,
    }


def run_exp2(protos: Dict[str, np.ndarray], log) -> Dict:
    t0 = time.perf_counter()
    log("\n================ EXPERIMENT 2: 4-LAYER ANATOMICAL CRANIAL HEAD ================")
    z0 = 0.01
    head_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False)
    head_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True)
    fwd_c = CEMForward(head_c)
    fwd_f = CEMForward(head_f)
    r_eff = np.sqrt(head_c.a * head_c.b)

    # 2A. Controlled dual-shunting attenuation table (hom vs 2layer vs 3layer vs 4layer)
    # Inclusion radius r_inc = 0.010 m (~0.114 * r_eff), averaged over 4 cardinal angles
    depths = [("shallow", 0.56), ("mid", 0.40), ("deep", 0.20)]
    angles = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    kinds = [("tumor", SIGMA_TUMOR), ("edema", SIGMA_EDEMA)]
    layers = ["hom", "2layer", "3layer", "4layer"]
    proto_list = ["adj_d1", "skip3_d4", "skip5_d6", "opp_unique", "hybrid_full"]

    atten_rows = []
    # Precompute reference voltages for each layer mode on head_c
    v_ref_cache: Dict[str, Dict[str, np.ndarray]] = {}
    for lmode in layers:
        s_bg = head_conductivity(head_c, lmode)
        _, U_bg, _ = fwd_c.solve_basis(s_bg, z0)
        v_ref_cache[lmode] = {pn: extract_voltages(U_bg, protos[pn]) for pn in proto_list}

    for lmode in layers:
        s_bg = head_conductivity(head_c, lmode)
        for kind_name, sig_inc in kinds:
            for d_name, r_n in depths:
                shifts_by_p = {pn: [] for pn in proto_list}
                abs_by_p = {pn: [] for pn in proto_list}
                for th in angles:
                    cx = r_n * head_c.a * np.cos(th)
                    cy = r_n * head_c.b * np.sin(th)
                    s_inc = add_inclusion(s_bg, head_c, cx, cy, r_inc=0.010, sigma_inc=sig_inc, region_mask=0)
                    _, U_inc, _ = fwd_c.solve_basis(s_inc, z0)
                    for pn in proto_list:
                        v_inc = extract_voltages(U_inc, protos[pn])
                        vr = v_ref_cache[lmode][pn]
                        shifts_by_p[pn].append(rel_shift_pct(v_inc, vr))
                        abs_by_p[pn].append(float(np.linalg.norm(v_inc - vr)))
                for pn in proto_list:
                    mean_pct = float(np.mean(shifts_by_p[pn]))
                    atten_rows.append({
                        "head_model": lmode,
                        "kind": kind_name,
                        "depth": d_name,
                        "r_norm": r_n,
                        "protocol": pn,
                        "rel_shift_pct_mean": mean_pct,
                        "rel_shift_pct_major_axis": float(0.5 * (shifts_by_p[pn][0] + shifts_by_p[pn][2])),
                        "rel_shift_pct_minor_axis": float(0.5 * (shifts_by_p[pn][1] + shifts_by_p[pn][3])),
                        "dv_abs_norm_mean": float(np.mean(abs_by_p[pn])),
                        "snr_margin_40db_db": float(20.0 * np.log10(mean_pct / 1.000)),
                        "snr_margin_50db_db": float(20.0 * np.log10(mean_pct / 0.316227766)),
                    })

    df_atten = pd.DataFrame(atten_rows)
    # Add attenuation factor relative to hom and 2layer
    hom_lut = df_atten[df_atten["head_model"] == "hom"].set_index(["kind", "depth", "protocol"])["rel_shift_pct_mean"]
    l2_lut = df_atten[df_atten["head_model"] == "2layer"].set_index(["kind", "depth", "protocol"])["rel_shift_pct_mean"]
    df_atten["atten_vs_hom"] = [
        float(hom_lut.loc[(r.kind, r.depth, r.protocol)] / max(r.rel_shift_pct_mean, 1e-12))
        for r in df_atten.itertuples()
    ]
    df_atten["atten_vs_2layer"] = [
        float(l2_lut.loc[(r.kind, r.depth, r.protocol)] / max(r.rel_shift_pct_mean, 1e-12))
        for r in df_atten.itertuples()
    ]
    df_atten.to_csv(RES_DIR / "exp2a_4layer_dual_shunting.csv", index=False)

    log("\n--- 2A. Controlled Dual-Shunting Attenuation (tumor, mid r=0.40, r_inc=10mm) ---")
    sub_a = df_atten[(df_atten["kind"] == "tumor") & (df_atten["depth"] == "mid") & (df_atten["protocol"].isin(["adj_d1", "skip3_d4", "skip5_d6", "hybrid_full"]))]
    log(sub_a[["head_model", "protocol", "rel_shift_pct_mean", "atten_vs_hom", "atten_vs_2layer", "snr_margin_40db_db", "snr_margin_50db_db"]].to_string(index=False))

    log("\n--- 2A. Controlled Dual-Shunting Attenuation (edema, mid r=0.40, r_inc=10mm) ---")
    sub_e = df_atten[(df_atten["kind"] == "edema") & (df_atten["depth"] == "mid") & (df_atten["protocol"].isin(["adj_d1", "skip3_d4", "skip5_d6", "hybrid_full"]))]
    log(sub_e[["head_model", "protocol", "rel_shift_pct_mean", "atten_vs_hom", "atten_vs_2layer", "snr_margin_40db_db", "snr_margin_50db_db"]].to_string(index=False))

    # 2B. Independent-mesh localization (head_coarse n_train=600 -> head_fine n_test=300)
    log("\n--- 2B. Independent-Mesh Localization (head_coarse n=600 -> head_fine n=300) ---")
    rng_tr = np.random.default_rng(SEED)
    rng_te = np.random.default_rng(SEED + 1000)
    n_train, n_test = 600, 300
    tr_cx, tr_cy, tr_ri, tr_si = _sample_brain_anomalies(rng_tr, head_c, n_train)
    te_cx, te_cy, te_ri, te_si = _sample_brain_anomalies(rng_te, head_f, n_test)
    tr_xy = np.stack([tr_cx / head_c.a, tr_cy / head_c.b], axis=1)
    te_xy = np.stack([te_cx / head_f.a, te_cy / head_f.b], axis=1)

    roi_mask_c = head_c.tri_region == 0
    roi_xy_c = np.stack([
        head_c.tri_centroid[roi_mask_c, 0] / head_c.a,
        head_c.tri_centroid[roi_mask_c, 1] / head_c.b,
    ], axis=1)

    loc_rows = []
    loc_scatter_cache = {}
    loc_protos = ["adj_d1", "skip3_d4", "skip5_d6", "hybrid_full"]

    for lmode in ["2layer", "3layer", "4layer"]:
        t_m = time.perf_counter()
        s_bg_c = head_conductivity(head_c, lmode)
        s_bg_f = head_conductivity(head_f, lmode)
        _, U_ref_c, _ = fwd_c.solve_basis(s_bg_c, z0)
        _, U_ref_f, _ = fwd_f.solve_basis(s_bg_f, z0)
        V_ref_c = {pn: extract_voltages(U_ref_c, protos[pn]) for pn in loc_protos}
        V_ref_f = {pn: extract_voltages(U_ref_f, protos[pn]) for pn in loc_protos}

        dV_tr = {pn: np.empty((n_train, len(protos[pn])), dtype=np.float64) for pn in loc_protos}
        dV_te = {pn: np.empty((n_test, len(protos[pn])), dtype=np.float64) for pn in loc_protos}

        for k in range(n_train):
            s_k = add_inclusion(s_bg_c, head_c, tr_cx[k], tr_cy[k], tr_ri[k], tr_si[k], region_mask=0)
            _, Uk, _ = fwd_c.solve_basis(s_k, z0)
            for pn in loc_protos:
                dV_tr[pn][k] = extract_voltages(Uk, protos[pn]) - V_ref_c[pn]

        for k in range(n_test):
            s_k = add_inclusion(s_bg_f, head_f, te_cx[k], te_cy[k], te_ri[k], te_si[k], region_mask=0)
            _, Uk, _ = fwd_f.solve_basis(s_k, z0)
            for pn in loc_protos:
                dV_te[pn][k] = extract_voltages(Uk, protos[pn]) - V_ref_f[pn]

        log(f"  Generated {lmode} ({n_train} coarse + {n_test} fine) in {time.perf_counter() - t_m:.2f} s")

        # Train/val split inside head_coarse for hyperparameter selection (450 fit / 150 val)
        n_fit = 450
        for pn in loc_protos:
            vr_norm_c = float(np.linalg.norm(V_ref_c[pn]))
            vr_norm_f = float(np.linalg.norm(V_ref_f[pn]))
            X_tr_clean = dV_tr[pn] / vr_norm_c
            X_te_clean = dV_te[pn] / vr_norm_f

            # Precompute GN projectors for candidate lambda_rel on head_coarse (no test leakage!)
            R_grid = {
                lam_r: _build_gn_tikhonov_projector(fwd_c, s_bg_c, z0, protos[pn], roi_mask_c, lam_r)
                for lam_r in [1e-4, 1e-3, 1e-2, 1e-1, 0.5]
            }

            for snr_db in [40.0, 50.0]:
                rng_n = np.random.default_rng(SEED + int(snr_db) * 100 + hash((lmode, pn)) % 97)
                X_tr_n = add_awgn(X_tr_clean, np.ones(n_train), snr_db, rng_n)
                X_te_n = add_awgn(X_te_clean, np.ones(n_test), snr_db, rng_n)

                # 1. Ridge_xy (tuned on coarse val slice 450:600)
                best_alpha, best_err = 1e-2, 1e9
                for alpha in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
                    mdl = Ridge(alpha=alpha)
                    mdl.fit(X_tr_n[:n_fit], tr_xy[:n_fit])
                    pred_v = mdl.predict(X_tr_n[n_fit:])
                    err_v = float(np.mean(np.linalg.norm(pred_v - tr_xy[n_fit:], axis=1)))
                    if err_v < best_err:
                        best_err, best_alpha = err_v, alpha
                ridge_mdl = Ridge(alpha=best_alpha)
                ridge_mdl.fit(X_tr_n, tr_xy)
                pred_ridge = ridge_mdl.predict(X_te_n)
                m_ridge = _eval_loc(pred_ridge, te_xy)
                loc_rows.append({
                    "head_model": lmode,
                    "protocol": pn,
                    "snr_db": snr_db,
                    "method": "Ridge_xy",
                    "hp": f"alpha={best_alpha:.0e}",
                    **m_ridge,
                })

                # 2. GN_Tikhonov_abs (lam_rel & thresh tuned on coarse val slice 450:600)
                best_cfg, best_gn_err = (1e-2, 0.5), 1e9
                for lam_r, R_m in R_grid.items():
                    for th_f in [0.4, 0.6, 0.75]:
                        pred_v = _gn_centroid_xy_norm(R_m, X_tr_n[n_fit:] * vr_norm_c, roi_xy_c, thresh_frac=th_f, power=2.0)
                        err_v = float(np.mean(np.linalg.norm(pred_v - tr_xy[n_fit:], axis=1)))
                        if err_v < best_gn_err:
                            best_gn_err = err_v
                            best_cfg = (lam_r, th_f)
                lam_best, th_best = best_cfg
                pred_gn = _gn_centroid_xy_norm(R_grid[lam_best], X_te_n * vr_norm_f, roi_xy_c, thresh_frac=th_best, power=2.0)
                m_gn = _eval_loc(pred_gn, te_xy)
                loc_rows.append({
                    "head_model": lmode,
                    "protocol": pn,
                    "snr_db": snr_db,
                    "method": "GN_Tikhonov_abs",
                    "hp": f"lam={lam_best:.0e},th={th_best:.2f}",
                    **m_gn,
                })

                if lmode == "4layer" and pn == "hybrid_full" and snr_db == 50.0:
                    loc_scatter_cache["4layer_hybrid_50db"] = {
                        "true_xy": te_xy.tolist(),
                        "ridge_xy": pred_ridge.tolist(),
                        "gn_xy": pred_gn.tolist(),
                    }

    df_loc = pd.DataFrame(loc_rows)
    df_loc.to_csv(RES_DIR / "exp2b_4layer_localization.csv", index=False)
    (RES_DIR / "exp2b_scatter_cache.json").write_text(json.dumps(loc_scatter_cache))

    log("\n--- 2B. 4-Layer Anatomical Localization Summary (head_fine, n_test=300) ---")
    sub_l = df_loc[df_loc["head_model"] == "4layer"]
    cols_l = ["protocol", "snr_db", "method", "pe_r_mean", "ang_err_med_deg", "s8_acc", "r_bias_slope", "hp"]
    log(sub_l[cols_l].to_string(index=False))

    log(f"Exp 2 finished in {time.perf_counter() - t0:.2f} s")
    return {"atten_rows": len(df_atten), "loc_rows": len(df_loc)}


def main() -> None:
    t_all = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    protos = build_cem_protocols(16)
    s1 = run_exp1(protos, log)
    s2 = run_exp2(protos, log)

    wall = time.perf_counter() - t_all
    log(f"\nTotal experiments wall time: {wall:.2f} s")
    (LOG_DIR / "run_experiments.txt").write_text("\n".join(lines) + "\n")

    summary = {
        "wall_time_s": wall,
        "seed": SEED,
        "label": "PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX",
        "dual_freq_slots_status": "UNVERIFIED_NEEDS_LITERATURE",
        "exp1": s1,
        "exp2": s2,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
