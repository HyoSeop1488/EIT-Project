"""Step 1-3 runner: 3D multi-anatomy parametric heads, matched P⊥, CircCNN_shared, TinyGN, MLP,
OOD specificity calibration, and rank1_detrend (allow_blind_batch_svd=False) drift recovery.

Zero repo mutations outside OUT_DIR. Zero .npz/.pt/.msh/.pkl/.pdf outputs.
"""
from __future__ import annotations

import csv
import json
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from common3d import (
    LBL_BRAIN,
    PROTOCOLS,
    SPACING_MM,
    Z_HEIGHT_NOM_MM,
    Head3DSpec,
    SharedEquivCircCNN,
    TinyMLP,
    angle_to_sector8,
    brain_radius_3d_mm,
    build_3d_head_grid,
    build_nuisance_matrix_3d_norm,
    build_rel_order_maps,
    build_tinygn_3d_bundle,
    conformal_quantile,
    extract_baseline_proxies,
    extract_rel_protocols,
    head3d_gammas,
    load_dielectric_config,
    make_ring_tensor,
    make_smooth_dipole_axis_real,
    verify_shared_circcnn,
)
from src.fvm3d_cem import (
    HAS_NUMBA,
    BrainAdjointModel,
    admittivity,
    assemble_fvm_cem_complex,
    build_adjoint_jacobians_all,
    build_protocols,
    build_smooth_electrodes,
    check_symmetry,
    make_sphere_mask_brain,
    solve_all_electrodes_fvm3d,
)
from src.protocols import build_protocol_pairs
from src.robust_pperp import ProjectorSpec, rank1_detrend, to_real, tune_soft_lambda
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    centroid_from_ds,
    compress_projector_svd,
    eval_svd_int8_sim,
    projector_from_svd,
)

SEED = 42
RHO_MIN = 0.15
RHO_MAX = 0.72
R_INC_MM_LO = 11.5
R_INC_MM_HI = 17.5
N_MC_TEST = 20
A_ELEC_M2 = 1.0e-4
SIGMA_T_MM = 5.0
SIGMA_Z_MM = 5.0

H0_BASE = dict(
    a_mm=95.0, b_mm=81.0,
    c2=0.030, s2=-0.020, c3=0.025, s3=0.015,
    t_scalp_mm=8.0, t_skull_mm=8.0, t_csf_mm=4.0,
    sk2=0.120, ss2=-0.080, rot_deg=0.0,
    z_height_mm=Z_HEIGHT_NOM_MM, si_taper=0.18,
    z_belt_offset_mm=0.0, dz_ring_mm=24.0,
)
R_REF_MEAN_M = float(0.72 * 0.5 * (H0_BASE["a_mm"] + H0_BASE["b_mm"]) * 1e-3)
PAIRS_REL = {p: build_protocol_pairs(p, 16, rel_order=True) for p in PROTOCOLS}


def make_head_families(rng: np.random.Generator) -> Dict[str, List[Head3DSpec]]:
    h0 = Head3DSpec("H0", "S_ref", **H0_BASE)
    # test_ID uses same nominal H0 geometry with distinct bg_variant conductivity scaling
    h0_id = Head3DSpec("H0_ID", "test_ID", **H0_BASE)

    m_tr = []
    for i in range(16):
        a = float(rng.uniform(88.0, 104.0))
        ar = float(rng.uniform(1.06, 1.32))
        b = a / ar
        m_tr.append(Head3DSpec(
            f"M_tr_{i:02d}", "M_train",
            a_mm=a, b_mm=b,
            c2=float(rng.uniform(-0.06, 0.06)),
            s2=float(rng.uniform(-0.06, 0.06)),
            c3=float(rng.uniform(-0.045, 0.045)),
            s3=float(rng.uniform(-0.045, 0.045)),
            t_scalp_mm=float(rng.uniform(6.0, 11.5)),
            t_skull_mm=float(rng.uniform(6.0, 11.0)),
            t_csf_mm=float(rng.uniform(4.8, 6.2)),
            sk2=float(rng.uniform(-0.18, 0.18)),
            ss2=float(rng.uniform(-0.18, 0.18)),
            rot_deg=float(rng.uniform(-10.0, 10.0)),
            z_height_mm=Z_HEIGHT_NOM_MM,
            si_taper=float(rng.uniform(0.14, 0.22)),
        ))

    m_va = []
    for i in range(10):
        a = float(rng.uniform(89.0, 103.0))
        ar = float(rng.uniform(1.07, 1.30))
        b = a / ar
        m_va.append(Head3DSpec(
            f"M_va_{i:02d}", "M_val",
            a_mm=a, b_mm=b,
            c2=float(rng.uniform(-0.055, 0.055)),
            s2=float(rng.uniform(-0.055, 0.055)),
            c3=float(rng.uniform(-0.04, 0.04)),
            s3=float(rng.uniform(-0.04, 0.04)),
            t_scalp_mm=float(rng.uniform(6.2, 11.2)),
            t_skull_mm=float(rng.uniform(6.2, 10.8)),
            t_csf_mm=float(rng.uniform(4.8, 6.0)),
            sk2=float(rng.uniform(-0.16, 0.16)),
            ss2=float(rng.uniform(-0.16, 0.16)),
            rot_deg=float(rng.uniform(-9.0, 9.0)),
            z_height_mm=Z_HEIGHT_NOM_MM,
            si_taper=float(rng.uniform(0.15, 0.21)),
        ))

    ood_sh = []
    for i, ar in enumerate([1.02, 1.04, 1.35, 1.39, 1.42, 1.37]):
        a = float(rng.uniform(90.0, 104.0))
        b = a / ar
        sgn = 1.0 if i % 2 == 0 else -1.0
        ood_sh.append(Head3DSpec(
            f"OOD_sh_{i:02d}", "test_OOD_shape",
            a_mm=a, b_mm=b,
            c2=float(sgn * rng.uniform(0.068, 0.090)),
            s2=float(-sgn * rng.uniform(0.065, 0.085)),
            c3=float(-sgn * rng.uniform(0.048, 0.068)),
            s3=float(sgn * rng.uniform(0.046, 0.065)),
            t_scalp_mm=8.0, t_skull_mm=8.0, t_csf_mm=5.0,
            sk2=float(sgn * rng.uniform(0.22, 0.30)),
            ss2=float(-sgn * rng.uniform(0.20, 0.28)),
            rot_deg=float(rng.choice([-12.0, 12.0, -8.0, 8.0])),
            z_height_mm=Z_HEIGHT_NOM_MM, si_taper=0.18,
        ))

    # 3 thin + 3 thick (skull >= 5.25 mm so 5.0 mm grid stays watertight!)
    thick_defs = [
        (5.5, 5.5, 4.8),
        (5.8, 5.8, 4.8),
        (6.0, 6.0, 4.8),
        (12.5, 12.5, 6.8),
        (13.8, 13.5, 7.2),
        (15.0, 14.5, 7.8),
    ]
    ood_th = [
        Head3DSpec(
            f"OOD_th_{i:02d}", "test_OOD_thick",
            a_mm=H0_BASE["a_mm"], b_mm=H0_BASE["b_mm"],
            c2=H0_BASE["c2"], s2=H0_BASE["s2"], c3=H0_BASE["c3"], s3=H0_BASE["s3"],
            t_scalp_mm=tsc, t_skull_mm=tsk, t_csf_mm=tcs,
            sk2=H0_BASE["sk2"], ss2=H0_BASE["ss2"], rot_deg=0.0,
            z_height_mm=Z_HEIGHT_NOM_MM, si_taper=0.18,
        )
        for i, (tsc, tsk, tcs) in enumerate(thick_defs)
    ]

    ood_rot = [
        Head3DSpec("OOD_rot_p45", "test_OOD_rot_2el", **{**H0_BASE, "rot_deg": 45.0}),
        Head3DSpec("OOD_rot_p22p5", "test_OOD_rot_1el", **{**H0_BASE, "rot_deg": 22.5}),
        Head3DSpec("OOD_rot_m15", "test_OOD_rot_offgrid", **{**H0_BASE, "rot_deg": -15.0}),
        Head3DSpec("OOD_rot_p15", "test_OOD_rot_offgrid", **{**H0_BASE, "rot_deg": 15.0}),
        Head3DSpec("OOD_rot_z_p4", "test_OOD_rot_zshift", **{**H0_BASE, "z_belt_offset_mm": 4.0}),
    ]
    return {
        "H0": [h0],
        "M_train": m_tr,
        "M_val": m_va,
        "test_ID": [h0_id],
        "test_OOD_shape": ood_sh,
        "test_OOD_thick": ood_th,
        "test_OOD_rot": ood_rot,
    }


def _sample_bg_variant(spec: Head3DSpec, rng: np.random.Generator) -> Head3DSpec:
    return Head3DSpec(**{
        **spec.to_dict(),
        "wm_scale": float(rng.uniform(0.94, 1.06)),
        "skull_scale": float(rng.uniform(0.90, 1.10)),
        "scalp_scale": float(rng.uniform(0.94, 1.06)),
        "csf_scale": float(rng.uniform(0.95, 1.05)),
        "z_scale": float(rng.uniform(0.92, 1.08)),
    })


def _prepare_head_state(spec: Head3DSpec, diel: dict, protos: dict, rmaps: dict, need_brain_adj: bool = False):
    """Assemble and solve healthy f1/f2 + electrode adjoint Jacobians (+ optional BrainAdjointModel)."""
    grid, th_rad, zs_mm, z_belt_mm, viol = build_3d_head_grid(spec, spacing_mm=SPACING_MM)
    patches, _ = build_smooth_electrodes(grid, th_rad, zs_mm, SIGMA_T_MM, SIGMA_Z_MM, A_ELEC_M2)
    g1, g2 = head3d_gammas(grid, spec, diel)
    z1, z2 = diel["z1"] * spec.z_scale, diel["z2"] * spec.z_scale
    A1 = assemble_fvm_cem_complex(grid, g1, patches, z1, check_sym=False)
    A2 = assemble_fvm_cem_complex(grid, g2, patches, z2, check_sym=False)
    sym_e = max(check_symmetry(A1), check_symmetry(A2))
    U1, X1, s1 = solve_all_electrodes_fvm3d(A1, grid.n_act, L=16)
    U2, X2, s2 = solve_all_electrodes_fvm3d(A2, grid.n_act, L=16)
    v1r = extract_rel_protocols(U1, protos, rmaps)
    v2r = extract_rel_protocols(U2, protos, rmaps)
    c_i = {p: v2r[p] / v1r[p] for p in PROTOCOLS}
    n2 = {p: float(np.linalg.norm(v2r[p])) for p in PROTOCOLS}
    bp = {p: extract_baseline_proxies(v1r[p], v2r[p]) for p in PROTOCOLS}

    J1_th, J1_ax, J1_zl = build_adjoint_jacobians_all(grid, g1, X1, th_rad, zs_mm, z1, A_ELEC_M2, SIGMA_T_MM, SIGMA_Z_MM)
    J2_th, J2_ax, J2_zl = build_adjoint_jacobians_all(grid, g2, X2, th_rad, zs_mm, z2, A_ELEC_M2, SIGMA_T_MM, SIGMA_Z_MM)

    F_nuis = {}
    for p in PROTOCOLS:
        F_nuis[p] = build_nuisance_matrix_3d_norm(
            J1_th, J1_ax, J1_zl, J2_th, J2_ax, J2_zl,
            v1r[p], v2r[p], z1, z2, PAIRS_REL[p],
        )

    adj = None
    if need_brain_adj:
        adj = BrainAdjointModel(grid, g1, g2, X1, X2, protos, PROTOCOLS, roi_labels=(LBL_BRAIN,))
        # Reorder S1_lin, S2_lin from std order to rel-order once!
        for p in PROTOCOLS:
            adj.S1_lin[p] = adj.S1_lin[p][rmaps[p], :]
            adj.S2_lin[p] = adj.S2_lin[p][rmaps[p], :]

    return {
        "spec": spec,
        "grid": grid,
        "th_rad": th_rad,
        "zs_mm": zs_mm,
        "z_belt_mm": z_belt_mm,
        "skull_viol": viol,
        "patches": patches,
        "g1": g1,
        "g2": g2,
        "z1": z1,
        "z2": z2,
        "X1": X1,
        "X2": X2,
        "v1r": v1r,
        "v2r": v2r,
        "c_i": c_i,
        "n2": n2,
        "bp": bp,
        "F_nuis": F_nuis,
        "adj": adj,
        "sym_err": sym_e,
        "recip_err": max(s1["recip_err"], s2["recip_err"]),
        "gauge_err": max(s1["gauge_err"], s2["gauge_err"]),
        "fallback": bool(s1["used_fallback_tol"] or s2["used_fallback_tol"]),
    }


def _sample_lesion(state: dict, split_tag: str, rng: np.random.Generator, forbidden_xyz: Optional[np.ndarray], min_sep_mm: float = 2.0):
    spec: Head3DSpec = state["spec"]
    grid = state["grid"]
    z_belt = state["z_belt_mm"]
    for _ in range(300):
        th = float(rng.uniform(0.0, 2.0 * np.pi))
        rho = float(np.sqrt(rng.uniform(RHO_MIN ** 2, RHO_MAX ** 2)))
        z_mm = float(rng.uniform(z_belt - 10.0, z_belt + 10.0))
        rb_mm = float(brain_radius_3d_mm(th, z_mm, spec, SPACING_MM))
        r_phys_mm = rho * rb_mm
        cx, cy = r_phys_mm * float(np.cos(th)), r_phys_mm * float(np.sin(th))
        if forbidden_xyz is not None and len(forbidden_xyz) > 0:
            d2 = np.sum((forbidden_xyz - np.array([[cx, cy, z_mm]])) ** 2, axis=1)
            if float(np.min(d2)) < min_sep_mm ** 2:
                continue
        r_inc_mm = float(rng.uniform(R_INC_MM_LO, R_INC_MM_HI))
        r_inc_mm = min(r_inc_mm, max(rb_mm - r_phys_mm, 8.0))
        r_inc_mm = max(r_inc_mm, 10.0)
        mk = make_sphere_mask_brain(grid, (cx, cy, z_mm), 2.0 * r_inc_mm, brain_labels=(LBL_BRAIN,))
        n_vox = int(mk.sum())
        if n_vox < 20:
            continue
        u = float(rng.random())
        if u < 0.50:
            p_type, y_2cls = "hem_clot", 0
        elif u < 0.75:
            p_type, y_2cls = "gbm", 1
        else:
            p_type, y_2cls = "edema", 1
        return {
            "split": split_tag,
            "shape_id": spec.shape_id,
            "is_anom": 1,
            "p_type": p_type,
            "y_2cls": y_2cls,
            "cx_mm": cx, "cy_mm": cy, "cz_mm": z_mm,
            "r_inc_mm": r_inc_mm, "n_vox": n_vox, "rho": rho,
            "sector8": angle_to_sector8(cx, cy),
            "quad4": int(np.floor(np.mod(np.degrees(th), 360.0) / 90.0)) % 4,
            "sig_mult": float(rng.uniform(0.90, 1.10)),
            "er_mult": float(rng.uniform(0.90, 1.10)),
        }
    raise RuntimeError(f"Could not sample lesion for {spec.shape_id} ({split_tag})")


def _sample_null(state: dict, split_tag: str, rng: np.random.Generator):
    spec: Head3DSpec = state["spec"]
    return {
        "split": split_tag,
        "shape_id": spec.shape_id,
        "is_anom": 0,
        "p_type": "normal",
        "y_2cls": -1,
        "cx_mm": 0.0, "cy_mm": 0.0, "cz_mm": state["z_belt_mm"],
        "r_inc_mm": 0.0, "n_vox": 0, "rho": 0.0,
        "sector8": -1, "quad4": -1,
        "sig_mult": 1.0, "er_mult": 1.0,
        "jitter_deg": rng.normal(0.0, 0.25, size=16),
        "dz_ax_mm": rng.normal(0.0, 0.5, size=16),
        "z_jit_rel": rng.normal(0.0, 0.05, size=16),
    }


def _solve_exact_nl_item(state: dict, it: dict, diel: dict, protos: dict, rmaps: dict):
    grid = state["grid"]
    if it["is_anom"] == 1:
        (s1, e1), (s2, e2) = diel["lesions"][it["p_type"]]
        gi1 = admittivity(s1 * it["sig_mult"], e1 * it["er_mult"], diel["f1"])
        gi2 = admittivity(s2 * it["sig_mult"], e2 * it["er_mult"], diel["f2"])
        mk = make_sphere_mask_brain(grid, (it["cx_mm"], it["cy_mm"], it["cz_mm"]), 2.0 * it["r_inc_mm"], brain_labels=(LBL_BRAIN,))
        g1p, g2p = state["g1"].copy(), state["g2"].copy()
        g1p[mk] = gi1
        g2p[mk] = gi2
        A1p = assemble_fvm_cem_complex(grid, g1p, state["patches"], state["z1"])
        A2p = assemble_fvm_cem_complex(grid, g2p, state["patches"], state["z2"])
        U1p, _, st1 = solve_all_electrodes_fvm3d(A1p, grid.n_act, L=16, x0_mat=state["X1"])
        U2p, _, st2 = solve_all_electrodes_fvm3d(A2p, grid.n_act, L=16, x0_mat=state["X2"])
    else:
        th_p = state["th_rad"] + np.deg2rad(it["jitter_deg"])
        zs_p = state["zs_mm"] + it["dz_ax_mm"]
        patches_p, _ = build_smooth_electrodes(grid, th_p, zs_p, SIGMA_T_MM, SIGMA_Z_MM, A_ELEC_M2)
        zv1 = state["z1"] * np.maximum(1.0 + it["z_jit_rel"], 0.5)
        zv2 = state["z2"] * np.maximum(1.0 + it["z_jit_rel"], 0.5)
        A1p = assemble_fvm_cem_complex(grid, state["g1"], patches_p, zv1)
        A2p = assemble_fvm_cem_complex(grid, state["g2"], patches_p, zv2)
        U1p, _, st1 = solve_all_electrodes_fvm3d(A1p, grid.n_act, L=16, x0_mat=state["X1"])
        U2p, _, st2 = solve_all_electrodes_fvm3d(A2p, grid.n_act, L=16, x0_mat=state["X2"])

    v1p = extract_rel_protocols(U1p, protos, rmaps)
    v2p = extract_rel_protocols(U2p, protos, rmaps)
    fb = bool(st1["used_fallback_tol"] or st2["used_fallback_tol"])
    out = {}
    for p in PROTOCOLS:
        out[p] = to_real((v2p[p] - state["c_i"][p] * v1p[p]) / state["n2"][p])
    return out, fb


def _solve_mw_item(state: dict, it: dict, diel: dict):
    if it["is_anom"] == 1:
        adj = state["adj"]
        (s1, e1), (s2, e2) = diel["lesions"][it["p_type"]]
        gi1 = admittivity(s1 * it["sig_mult"], e1 * it["er_mult"], diel["f1"])
        gi2 = admittivity(s2 * it["sig_mult"], e2 * it["er_mult"], diel["f2"])
        b_idx = adj.sphere_brain_indices((it["cx_mm"], it["cy_mm"], it["cz_mm"]), 2.0 * it["r_inc_mm"])
        dv1, dv2 = adj.predict_mw_born(b_idx, gi1, gi2)
        return {p: to_real((dv2[p] - state["c_i"][p] * dv1[p]) / state["n2"][p]) for p in PROTOCOLS}
    else:
        # Linearized 3D electrode nuisance vector matching exact build_nuisance_matrix_3d_norm scaling
        u = np.concatenate([
            it["jitter_deg"] / 0.25,
            it["dz_ax_mm"] / 0.5,
            it["z_jit_rel"] / 0.05,
        ])
        return {p: state["F_nuis"][p] @ u for p in PROTOCOLS}


def add_white_noise(X: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sigma_elem = (10.0 ** (-snr_db / 20.0)) / np.sqrt(X.shape[1])
    return X + rng.normal(0.0, sigma_elem, size=X.shape)


def empirical_mean_corr(X_noise: np.ndarray) -> float:
    C = np.corrcoef(X_noise, rowvar=False)
    mask = ~np.eye(C.shape[0], dtype=bool)
    vals = C[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float("nan")


def compute_loc_metrics(pred_xy_m: np.ndarray, true_xy_m: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray):
    ang_p = np.mod(np.degrees(np.arctan2(pred_xy_m[:, 1], pred_xy_m[:, 0])), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy_m[:, 1], true_xy_m[:, 0])), 360.0)
    s8_p = (np.floor(ang_p / 45.0).astype(int)) % 8
    q4_p = (np.floor(ang_p / 90.0).astype(int)) % 4
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_err = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(ang_p - ang_t)))))
    pe_r = np.linalg.norm(pred_xy_m - true_xy_m, axis=1) / R_REF_MEAN_M
    return {
        "sec8": float(np.mean(d_sec == 0)),
        "sec8_pm1": float(np.mean(d_sec <= 1)),
        "quad4": float(np.mean(q4_p == true_q4)),
        "mae_deg": float(np.mean(ang_err)),
        "pe_r_med": float(np.median(pe_r)),
    }


def compute_s8_metrics(probs: np.ndarray, true_xy_m: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray):
    s8_p = np.argmax(probs, axis=1)
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_c = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)
    ang_p = np.mod(np.degrees(np.arctan2(probs @ np.sin(ang_c), probs @ np.cos(ang_c))), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy_m[:, 1], true_xy_m[:, 0])), 360.0)
    q4_p = (np.floor(ang_p / 90.0).astype(int)) % 4
    ang_err = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(ang_p - ang_t)))))
    return {
        "sec8": float(np.mean(d_sec == 0)),
        "sec8_pm1": float(np.mean(d_sec <= 1)),
        "quad4": float(np.mean(q4_p == true_q4)),
        "mae_deg": float(np.mean(ang_err)),
    }


def eval_bin_score(scores: np.ndarray, y: np.ndarray, th: np.ndarray | float) -> dict:
    auroc = float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan")
    pred = (scores >= th).astype(int)
    pos, neg = y == 1, y == 0
    return {
        "auroc": auroc,
        "recall_at_th": float(np.mean(pred[pos] == 1)) if np.any(pos) else float("nan"),
        "actual_spec": float(np.mean(pred[neg] == 0)) if np.any(neg) else float("nan"),
    }


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    t_start = time.perf_counter()
    for sub in ("results", "plots", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 0. Sanity gates: SharedEquivCircCNN + rank1_detrend blind guard
    checks = verify_shared_circcnn(eps=1e-6)
    assert all(checks[k] < 1e-10 for k in ("eq_bin_1el", "eq_2cls_1el", "eq_s8_2el", "eq_xy_1el", "eq_opp8_antipar"))
    assert checks["max_fd_grad_rel"] < 1e-5
    guard_ok = False
    try:
        rank1_detrend(np.ones((4, 16)), cal_frames=None, allow_blind_batch_svd=False)
    except ValueError:
        guard_ok = True
    assert guard_ok, "allow_blind_batch_svd=False failed to raise ValueError!"
    print(f"[Gate 0] SharedEquivCircCNN PASS (max_grad={checks['max_fd_grad_rel']:.2e}), rank1_detrend guard PASS", flush=True)

    diel = load_dielectric_config()
    protos = build_protocols(PROTOCOLS, n_el=16)
    rmaps = build_rel_order_maps(protos)
    fams = make_head_families(rng)

    tr_ids = {s.shape_id for s in fams["M_train"]}
    va_ids = {s.shape_id for s in fams["M_val"]}
    te_ids = {s.shape_id for s in fams["test_ID"] + fams["test_OOD_shape"] + fams["test_OOD_thick"] + fams["test_OOD_rot"]}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    assert fams["H0"][0].shape_id not in (tr_ids | va_ids | te_ids)

    # 1. Prepare all 3D head states
    t_prep = time.perf_counter()
    print("[Step 1A] Solving healthy 3D FVM-CEM states & adjoint Jacobians...", flush=True)
    fallback_total = 0
    max_sym, max_recip, max_gauge = 0.0, 0.0, 0.0
    skull_viol_total = 0

    def _reg_state(st):
        nonlocal fallback_total, max_sym, max_recip, max_gauge, skull_viol_total
        fallback_total += int(st["fallback"])
        max_sym = max(max_sym, st["sym_err"])
        max_recip = max(max_recip, st["recip_err"])
        max_gauge = max(max_gauge, st["gauge_err"])
        skull_viol_total += st["skull_viol"]
        return st

    st_h0 = _reg_state(_prepare_head_state(fams["H0"][0], diel, protos, rmaps, need_brain_adj=True))
    st_m_tr = [_reg_state(_prepare_head_state(_sample_bg_variant(sp, rng), diel, protos, rmaps, need_brain_adj=True)) for sp in fams["M_train"]]
    st_m_va = [_reg_state(_prepare_head_state(_sample_bg_variant(sp, rng), diel, protos, rmaps, need_brain_adj=True)) for sp in fams["M_val"]]
    st_id = [_reg_state(_prepare_head_state(_sample_bg_variant(fams["test_ID"][0], rng), diel, protos, rmaps, need_brain_adj=False))]
    st_ood_sh = [_reg_state(_prepare_head_state(_sample_bg_variant(sp, rng), diel, protos, rmaps, need_brain_adj=False)) for sp in fams["test_OOD_shape"]]
    st_ood_th = [_reg_state(_prepare_head_state(_sample_bg_variant(sp, rng), diel, protos, rmaps, need_brain_adj=False)) for sp in fams["test_OOD_thick"]]
    st_ood_rot = [_reg_state(_prepare_head_state(_sample_bg_variant(sp, rng), diel, protos, rmaps, need_brain_adj=False)) for sp in fams["test_OOD_rot"]]
    t_prep_s = time.perf_counter() - t_prep
    print(f"  Prepared 44 3D head states in {t_prep_s:.1f}s (sym={max_sym:.2e}, recip={max_recip:.2e}, gauge={max_gauge:.2e}, fb={fallback_total}, skull_viol={skull_viol_total})", flush=True)

    # 2. Sample test_* splits FIRST (for strict 3D spatial disjointness)
    t_gen = time.perf_counter()
    test_xyz_list = []
    split_items: Dict[str, List[Tuple[dict, dict]]] = {}

    def _fill_test(sname: str, states: List[dict], n_les: int, n_null: int, tags: Optional[List[str]] = None):
        lst = []
        for i in range(n_les):
            st = states[i % len(states)]
            tg = tags[i % len(tags)] if tags else sname
            it = _sample_lesion(st, tg, rng, None)
            lst.append((st, it))
            test_xyz_list.append((it["cx_mm"], it["cy_mm"], it["cz_mm"]))
        for i in range(n_null):
            st = states[i % len(states)]
            tg = tags[i % len(tags)] if tags else sname
            lst.append((st, _sample_null(st, tg, rng)))
        split_items[sname] = lst

    _fill_test("test_ID", st_id, 60, 40)
    _fill_test("test_OOD_shape", st_ood_sh, 60, 40)
    _fill_test("test_OOD_thick", st_ood_th, 60, 60)
    # test_OOD_rot: 5 configs -> 50 les + 35 nulls (10+7 per config!)
    rot_tags = [st["spec"].split for st in st_ood_rot]
    _fill_test("test_OOD_rot", st_ood_rot, 50, 35, tags=rot_tags)
    forbidden_xyz = np.asarray(test_xyz_list, dtype=np.float64)

    # M_train (16 shapes: 1,200 MW-Born lesions + 400 linearized-adjoint nulls)
    m_tr_list = []
    for i in range(1200):
        st = st_m_tr[i % len(st_m_tr)]
        m_tr_list.append((st, _sample_lesion(st, "M_train", rng, forbidden_xyz)))
    for i in range(400):
        st = st_m_tr[i % len(st_m_tr)]
        m_tr_list.append((st, _sample_null(st, "M_train", rng)))
    split_items["M_train"] = m_tr_list

    # M_val (10 shapes: 400 MW-Born lesions + 100 EXACT NL nulls for unbiased spec calibration!)
    m_va_list = []
    for i in range(400):
        st = st_m_va[i % len(st_m_va)]
        m_va_list.append((st, _sample_lesion(st, "M_val", rng, forbidden_xyz)))
    for i in range(100):
        st = st_m_va[i % len(st_m_va)]
        m_va_list.append((st, _sample_null(st, "M_val", rng)))
    split_items["M_val"] = m_va_list

    # Verify 3D spatial disjointness
    tr_xyz = np.array([(it["cx_mm"], it["cy_mm"], it["cz_mm"]) for _, it in m_tr_list + m_va_list if it["is_anom"] == 1])
    min_d_mm = float("inf")
    for k in range(0, len(forbidden_xyz), 50):
        d2 = np.sum((forbidden_xyz[k:k+50, None, :] - tr_xyz[None, :, :]) ** 2, axis=2)
        min_d_mm = min(min_d_mm, float(np.sqrt(np.min(d2))))
    assert min_d_mm >= 1.99, f"3D spatial leak! min_d={min_d_mm:.3f} mm"
    print(f"[Step 1B] Strict 3D disjointness PASS: min test<->train/val dist = {min_d_mm:.3f} mm", flush=True)

    # Save cross-section slices for plotting before solving
    plot_slices = {}
    for label, st in [("H0", st_h0), ("OOD_sh_02", st_ood_sh[2]), ("OOD_th_00_thin", st_ood_th[0]), ("OOD_th_05_thick", st_ood_th[5])]:
        g = st["grid"]
        plot_slices[label] = {
            "xy": g.vol[:, :, g.iz_belt].copy(),
            "xz": g.vol[:, g.vol.shape[1] // 2, :].copy(),
            "xs": g.xs.copy(), "ys": g.ys.copy(), "zs": g.zs.copy(),
            "iz": g.iz_belt, "z_belt": st["z_belt_mm"],
        }

    # Quick adjoint-null parity check on 3 M_train nulls vs exact NL
    null_parity = []
    for k in range(3):
        st_n, it_n = m_tr_list[1200 + k * 50]
        lin_o = _solve_mw_item(st_n, it_n, diel)
        nl_o, fb = _solve_exact_nl_item(st_n, it_n, diel, protos, rmaps)
        fallback_total += int(fb)
        for p in PROTOCOLS:
            rel = float(np.linalg.norm(lin_o[p] - nl_o[p]) / max(np.linalg.norm(nl_o[p]), 1e-30))
            null_parity.append({"idx": k, "protocol": p, "lin_vs_nl_rel": round(rel, 4)})
    print(f"  Adjoint null vs exact NL rel_diff (3 draws): {null_parity}", flush=True)

    # Solve MW-Born M_train & M_val lesions, exact NL M_val nulls & ALL test_* splits!
    data_raw: Dict[str, Dict[str, np.ndarray]] = {}
    meta_rows = []
    for sname in ("M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
        lst = split_items[sname]
        n = len(lst)
        Xo = np.empty((n, 192), dtype=np.float64)
        Xs = np.empty((n, 384), dtype=np.float64)
        Bo = np.empty((n, 6), dtype=np.float64)
        Bs = np.empty((n, 6), dtype=np.float64)
        t0s = time.perf_counter()
        n_nl = 0
        for i, (st, it) in enumerate(lst):
            Bo[i] = st["bp"]["opp_unique_d8"]
            Bs[i] = st["bp"]["skip5_d6"]
            use_nl = sname.startswith("test_") or (sname == "M_val" and it["is_anom"] == 0)
            if use_nl:
                res, fb = _solve_exact_nl_item(st, it, diel, protos, rmaps)
                fallback_total += int(fb)
                n_nl += 1
            else:
                res = _solve_mw_item(st, it, diel)
            Xo[i] = res["opp_unique_d8"]
            Xs[i] = res["skip5_d6"]
            sd = st["spec"]
            meta_rows.append({
                "split": it["split"], "shape_id": it["shape_id"], "is_anom": it["is_anom"],
                "p_type": it["p_type"], "y_2cls": it["y_2cls"],
                "cx_mm": f"{it['cx_mm']:.3f}", "cy_mm": f"{it['cy_mm']:.3f}", "cz_mm": f"{it['cz_mm']:.3f}",
                "r_inc_mm": f"{it['r_inc_mm']:.3f}", "n_vox": int(it["n_vox"]),
                "rho": f"{it['rho']:.4f}", "sector8": it["sector8"], "quad4": it["quad4"],
                "a_mm": f"{sd.a_mm:.2f}", "b_mm": f"{sd.b_mm:.2f}",
                "t_scalp_mm": f"{sd.t_scalp_mm:.2f}", "t_skull_mm": f"{sd.t_skull_mm:.2f}",
                "t_csf_mm": f"{sd.t_csf_mm:.2f}", "rot_deg": f"{sd.rot_deg:.2f}",
                "z_belt_mm": f"{st['z_belt_mm']:.2f}", "solver": "exact_NL" if use_nl else "MW_Born_or_Adj",
            })
        data_raw[sname] = {
            "opp_unique_d8": Xo, "skip5_d6": Xs,
            "bp_opp_unique_d8": Bo, "bp_skip5_d6": Bs,
            "y_bin": np.array([it["is_anom"] for _, it in lst], dtype=int),
            "y_2cls": np.array([it["y_2cls"] for _, it in lst], dtype=int),
            "p_type": np.array([it["p_type"] for _, it in lst], dtype=object),
            "s8": np.array([it["sector8"] for _, it in lst], dtype=int),
            "q4": np.array([it["quad4"] for _, it in lst], dtype=int),
            "xy_m": np.array([(it["cx_mm"] * 1e-3, it["cy_mm"] * 1e-3) for _, it in lst], dtype=np.float64),
            "rho": np.array([it["rho"] for _, it in lst], dtype=np.float64),
            "subsplit": np.array([it["split"] for _, it in lst], dtype=object),
            "shape_id": np.array([it["shape_id"] for _, it in lst], dtype=object),
        }
        ra = data_raw[sname]["rho"][data_raw[sname]["y_bin"] == 1]
        assert float(ra.min()) >= RHO_MIN - 1e-9 and float(ra.max()) <= RHO_MAX + 1e-9
        print(f"  Solved {sname:14s}: N={n:4d} (exact_NL={n_nl:3d}, anom={int(data_raw[sname]['y_bin'].sum()):4d}, null={int((1-data_raw[sname]['y_bin']).sum()):3d}, rho=[{ra.min():.3f},{ra.max():.3f}]) in {time.perf_counter()-t0s:.1f}s", flush=True)

    write_csv(OUT_DIR / "results" / "exp1_splits_meta.csv", meta_rows)
    t_gen_s = time.perf_counter() - t_gen
    print(f"[Step 1B] All data solved in {t_gen_s:.1f}s (total fallbacks={fallback_total})", flush=True)

    # 3. Matched P_perp Suite (IDENTICAL preset definitions on BOTH protocols!)
    projs: Dict[str, Dict[str, ProjectorSpec]] = {p: {} for p in PROTOCOLS}
    for p in PROTOCOLS:
        F_h0 = st_h0["F_nuis"][p]
        U0, s0, _ = np.linalg.svd(F_h0, full_matrices=False)
        projs[p]["H0_r32"] = ProjectorSpec("H0_r32", "hard", U0[:, :32].copy(), s0[:32].copy(), 0.0, 32.0, "H0_only")

        F_m = np.hstack([st["F_nuis"][p] for st in st_m_tr]) / np.sqrt(len(st_m_tr))
        Um, sm, _ = np.linalg.svd(F_m, full_matrices=False)
        for r in (24, 32):
            nm = f"Ens_M_r{r}"
            projs[p][nm] = ProjectorSpec(nm, "hard", Um[:, :r].copy(), sm[:r].copy(), 0.0, float(r), "Ens_M_train16")
        lam, _, er = tune_soft_lambda(sm, target_supp_frac=0.995)
        projs[p]["Ens_M_soft_e995"] = ProjectorSpec("Ens_M_soft_e995", "soft", Um.copy(), sm.copy(), lam, er, "Ens_M_train16")

    # Exp 1: Null suppression & lesion retention %
    ret_rows = []
    for p in PROTOCOLS:
        for pname, proj in projs[p].items():
            supp = {}
            for sn in ("M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                Xn = data_raw[sn][p][data_raw[sn]["y_bin"] == 0]
                raw_rms = float(np.sqrt(np.mean(np.sum(Xn ** 2, axis=1))))
                pr_rms = float(np.sqrt(np.mean(np.sum(proj.apply(Xn) ** 2, axis=1))))
                supp[sn] = (raw_rms * 100.0, pr_rms * 100.0, raw_rms / max(pr_rms, 1e-18))
            for sn in ("M_val", "test_ID", "test_OOD_thick"):
                d = data_raw[sn]
                for pt in ("all", "hem_clot", "gbm", "edema"):
                    mk = (d["y_bin"] == 1) if pt == "all" else ((d["y_bin"] == 1) & (d["p_type"] == pt))
                    X_sub = d[p][mk]
                    n_raw = np.linalg.norm(X_sub, axis=1)
                    n_pr = np.linalg.norm(proj.apply(X_sub), axis=1)
                    rets = (n_pr / np.maximum(n_raw, 1e-18)) * 100.0
                    ret_rows.append({
                        "protocol": p, "projector": pname, "kind": proj.kind, "eff_rank": round(proj.eff_rank, 2),
                        "split": sn, "pathology": pt, "n": int(mk.sum()),
                        "ret_pct_mean": round(float(np.mean(rets)), 3),
                        "ret_pct_p10": round(float(np.percentile(rets, 10)), 3),
                        "null_supp_M_val": round(supp["M_val"][2], 3),
                        "null_supp_ID": round(supp["test_ID"][2], 3),
                        "null_supp_OOD_shape": round(supp["test_OOD_shape"][2], 3),
                        "null_supp_OOD_thick": round(supp["test_OOD_thick"][2], 3),
                        "null_supp_OOD_rot": round(supp["test_OOD_rot"][2], 3),
                        "null_rms_OOD_thick_pct": round(supp["test_OOD_thick"][1], 5),
                    })
    write_csv(OUT_DIR / "results" / "exp1_3d_pperp_retention_and_null_supp.csv", ret_rows)

    # Inspect actual 3D post-P⊥ SNR distribution on M_val (Ens_M_r32, opp8) to lock informative 3-point SNR band
    ma_va = data_raw["M_val"]["y_bin"] == 1
    snr_dist = {}
    for p in PROTOCOLS:
        norms_pr = np.linalg.norm(projs[p]["Ens_M_r32"].apply(data_raw["M_val"][p][ma_va]), axis=1)
        snrs_0 = -20.0 * np.log10(np.maximum(norms_pr, 1e-15))
        snr_dist[p] = {f"p{q}": round(float(np.percentile(snrs_0, q)), 2) for q in (10, 25, 50, 75, 90)}
        for pt in ("hem_clot", "gbm", "edema"):
            mk = ma_va & (data_raw["M_val"]["p_type"] == pt)
            n_pt = np.linalg.norm(projs[p]["Ens_M_r32"].apply(data_raw["M_val"][p][mk]), axis=1)
            snr_dist[p][f"{pt}_med"] = round(float(np.median(-20.0 * np.log10(np.maximum(n_pt, 1e-15)))), 2)
    p50_o = snr_dist["opp_unique_d8"]["p50"]
    mid_snr = float(int(round(p50_o)))
    SNRS_DB = (mid_snr - 7.0, mid_snr, mid_snr + 7.0)
    print(f"[Exp 1] M_val Ens_M_r32 3D SNR_0p dist: {snr_dist}", flush=True)
    print(f"[Exp 1] Locked 3-point SNR band: {SNRS_DB} dB", flush=True)

    # Save representative raw slices for Step 3 plotting (compact inline JSON-less temp array in memory -> plot in step2!)
    np_slices_path = OUT_DIR / "logs" / "plot_state_tmp.json"  # NOT .npz! Store compact int lists!

    # ------------------------------------------------------------------
    # Exp 2: Models under MATCHED P⊥ (H0_r32 AND Ens_M_r32) on BOTH protocols
    # ------------------------------------------------------------------
    t_exp2 = time.perf_counter()
    eval_splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot",
                   "test_OOD_rot_2el", "test_OOD_rot_1el", "test_OOD_rot_offgrid", "test_OOD_rot_zshift"]
    exp2_rows = []
    cal_rows = []
    budget_rows = []
    curve_rows = []
    exp3_rows = []
    exp3_corr_log = []

    # Exact TinyML footprints (assert <= 24,576 B where budgeted!)
    fp_sh8 = SharedEquivCircCNN(24, H1=8, H2=8, Hh=8, include_xy=True).footprint()
    fp_sh12 = SharedEquivCircCNN(24, H1=12, H2=12, Hh=8, include_xy=True).footprint()
    for p in PROTOCOLS:
        M_real = 192 if p == "opp_unique_d8" else 384
        tgn_b = 12 * (96 + M_real) + 8 * 12 + 8 * 96 + 4
        tgn_m = 12 * (96 + M_real)
        if p == "opp_unique_d8":
            mlp_h_b, mlp_h_s, mlp_h_c = (32, 16), (32, 16), (24, 12)
        else:
            mlp_h_b, mlp_h_s, mlp_h_c = (24, 12), (24, 12), (10, 6)
        fb = TinyMLP(M_real, mlp_h_b, "binary").footprint()
        fs = TinyMLP(M_real, mlp_h_s, "sector8").footprint()
        fc = TinyMLP(M_real, mlp_h_c, "2class").footprint()
        mlp_3h_b = fb["est_int8_bytes"] + fs["est_int8_bytes"] + fc["est_int8_bytes"]
        mlp_3h_m = fb["macs"] + fs["macs"] + fc["macs"]
        budget_rows.extend([
            {"protocol": p, "model": "CircCNN_shared_H8", "n_heads": "3 (bin+s8+2cls)", "est_int8_bytes": fp_sh8["est_int8_bytes_3head"], "macs_worst": fp_sh8["macs_3head_worst"], "under_24kib": fp_sh8["est_int8_bytes_3head"] <= 24576, "under_35k_macs_worst": fp_sh8["macs_3head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "CircCNN_shared_H8", "n_heads": "4 (bin+s8+2cls+xy)", "est_int8_bytes": fp_sh8["est_int8_bytes_4head"], "macs_worst": fp_sh8["macs_4head_worst"], "under_24kib": fp_sh8["est_int8_bytes_4head"] <= 24576, "under_35k_macs_worst": fp_sh8["macs_4head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "CircCNN_shared_H12", "n_heads": "4 (bin+s8+2cls+xy)", "est_int8_bytes": fp_sh12["est_int8_bytes_4head"], "macs_worst": fp_sh12["macs_4head_worst"], "under_24kib": fp_sh12["est_int8_bytes_4head"] <= 24576, "under_35k_macs_worst": fp_sh12["macs_4head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "MLP_budgeted", "n_heads": "3 (bin+s8+2cls)", "est_int8_bytes": mlp_3h_b, "macs_worst": mlp_3h_m, "under_24kib": mlp_3h_b <= 24576, "under_35k_macs_worst": mlp_3h_m <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "TinyGN_grid96_k12", "n_heads": "xy (centroid)", "est_int8_bytes": tgn_b, "macs_worst": tgn_m, "under_24kib": tgn_b <= 24576, "under_35k_macs_worst": tgn_m <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
        ])

    for proto in PROTOCOLS:
        M_real = 192 if proto == "opp_unique_d8" else 384
        mlp_h_b, mlp_h_s, mlp_h_c = ((32, 16), (32, 16), (24, 12)) if proto == "opp_unique_d8" else ((24, 12), (24, 12), (10, 6))
        for pp_name in ("H0_r32", "Ens_M_r32"):
            proj = projs[proto][pp_name]
            tgn = build_tinygn_3d_bundle(st_h0["adj"], st_h0["v1r"][proto], st_h0["v2r"][proto], proto, proj, H0_BASE["a_mm"], H0_BASE["b_mm"])
            Xp = {sn: proj.apply(data_raw[sn][proto]) for sn in ("M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot")}

            for snr_db in SNRS_DB:
                nrng = np.random.default_rng(SEED + int(snr_db) * 100 + (0 if proto == "opp_unique_d8" else 31) + (0 if pp_name == "H0_r32" else 7))
                Xtr = add_white_noise(Xp["M_train"], snr_db, nrng)
                Xva = add_white_noise(Xp["M_val"], snr_db, nrng)
                X_te_mc = {sn: [add_white_noise(Xp[sn], snr_db, nrng) for _ in range(N_MC_TEST)] for sn in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot")}

                yb_tr, yb_va = data_raw["M_train"]["y_bin"], data_raw["M_val"]["y_bin"]
                ma_tr, ma_va = yb_tr == 1, yb_va == 1
                c2_tr, c2_va = data_raw["M_train"]["y_2cls"], data_raw["M_val"]["y_2cls"]
                s8_tr, s8_va = data_raw["M_train"]["s8"], data_raw["M_val"]["s8"]
                q4_tr, q4_va = data_raw["M_train"]["q4"], data_raw["M_val"]["q4"]
                xy_tr, xy_va = data_raw["M_train"]["xy_m"], data_raw["M_val"]["xy_m"]
                xy_tr_n, xy_va_n = xy_tr / R_REF_MEAN_M, xy_va / R_REF_MEAN_M

                # --- 1. LogReg_Ridge ---
                th_lr = float(np.quantile(np.linalg.norm(Xva[yb_va == 0], axis=1), 0.95))
                sc_lr = StandardScaler().fit(Xtr[ma_tr])
                Xtr_sc, Xva_sc = sc_lr.transform(Xtr[ma_tr]), sc_lr.transform(Xva[ma_va])
                best_c, best_acc = 1.0, -1.0
                for C in (0.01, 0.1, 1.0, 10.0):
                    acc = float(np.mean(LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(Xtr_sc, s8_tr[ma_tr]).predict(Xva_sc) == s8_va[ma_va]))
                    if acc > best_acc:
                        best_acc, best_c = acc, C
                lr_s8 = LogisticRegression(C=best_c, max_iter=1500, random_state=SEED).fit(Xtr_sc, s8_tr[ma_tr])
                lr_2c = LogisticRegression(C=best_c, max_iter=1500, random_state=SEED).fit(Xtr_sc, c2_tr[ma_tr])
                best_a, best_pe = 10.0, float("inf")
                for a in (1.0, 10.0, 100.0, 1000.0):
                    pe = float(np.median(np.linalg.norm(Ridge(alpha=a).fit(Xtr_sc, xy_tr_n[ma_tr]).predict(Xva_sc) - xy_va_n[ma_va], axis=1)))
                    if pe < best_pe:
                        best_pe, best_a = pe, a
                rg_xy = Ridge(alpha=best_a).fit(Xtr_sc, xy_tr_n[ma_tr])

                def _eval_lr(Xin, d_yb, d_s8, d_q4, d_c2, d_xy):
                    bm = eval_bin_score(np.linalg.norm(Xin, axis=1), d_yb, th_lr)
                    ma = d_yb == 1
                    Xa = sc_lr.transform(Xin[ma])
                    sm = compute_s8_metrics(lr_s8.predict_proba(Xa), d_xy[ma], d_s8[ma], d_q4[ma])
                    lm = compute_loc_metrics(rg_xy.predict(Xa) * R_REF_MEAN_M, d_xy[ma], d_s8[ma], d_q4[ma])
                    b2 = float(balanced_accuracy_score(d_c2[ma], lr_2c.predict(Xa)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                for lbl, Xin, dk in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                    d = data_raw[dk]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "LogReg_Ridge", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_lr(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"])})
                for sname in eval_splits:
                    src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d = data_raw[src]
                    mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                    ms = [_eval_lr(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy_m"][mk]) for dr in X_te_mc[src]]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "LogReg_Ridge", "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 2. TinyGN_grid96_k12 (lam_rel=10.0 damped + s_col_ref) ---
                U_t, sv_t, Vt_t, sc_t, tr_t = tgn["tikh_svd"]
                R_full = projector_from_svd(U_t, sv_t, Vt_t, sc_t, tr_t, lam_rel=10.0)
                Uf, Vf = compress_projector_svd(R_full, rank=12)
                R_k12 = Uf @ Vf
                th_tgn = float(np.quantile(np.linalg.norm((R_k12 @ Xva.T)[:, yb_va == 0], axis=0), 0.95))

                def _eval_tgn(Xin, d_yb, d_s8, d_q4, d_xy, qt="fp32"):
                    ma = d_yb == 1
                    if qt == "fp32":
                        imgs = R_k12 @ Xin.T
                        bm = eval_bin_score(np.linalg.norm(imgs, axis=0), d_yb, th_tgn)
                        pxy = centroid_from_ds(np.abs(imgs[:, ma]), tgn["xy_phys_m"], thresh_frac=0.5, power=2.0)
                    else:
                        pxy, _, _ = eval_svd_int8_sim(Uf, Vf, Xin[ma], tgn["xy_phys_m"], th=0.5, power=2.0)
                        bm = {"auroc": float("nan"), "recall_at_th": float("nan"), "actual_spec": float("nan")}
                    lm = compute_loc_metrics(pxy, d_xy[ma], d_s8[ma], d_q4[ma])
                    return {**bm, **lm, "bal2": float("nan")}

                for lbl, Xin, dk in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                    d = data_raw[dk]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "TinyGN_grid96_k12", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_tgn(Xin, d["y_bin"], d["s8"], d["q4"], d["xy_m"], "fp32")})
                for sname in eval_splits:
                    src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d = data_raw[src]
                    mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                    for qt in ("fp32", "int8_sim"):
                        ms = [_eval_tgn(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["xy_m"][mk], qt) for dr in X_te_mc[src]]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "TinyGN_grid96_k12", "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 3. MLP_budgeted (<= 24 KiB, bin+s8+2cls) ---
                mb = TinyMLP(M_real, mlp_h_b, "binary", seed=SEED)
                mb.fit(Xtr, yb_tr, Xva, yb_va, epochs=75, batch_size=64, lr=3e-3, weight_decay=1e-3, seed=SEED)
                ms8 = TinyMLP(M_real, mlp_h_s, "sector8", seed=SEED + 1)
                ms8.fit(Xtr[ma_tr], s8_tr[ma_tr], Xva[ma_va], s8_va[ma_va], epochs=75, batch_size=64, lr=3e-3, weight_decay=1e-3, seed=SEED + 1)
                m2c = TinyMLP(M_real, mlp_h_c, "2class", seed=SEED + 2)
                m2c.fit(Xtr[ma_tr], c2_tr[ma_tr], Xva[ma_va], c2_va[ma_va], epochs=75, batch_size=64, lr=3e-3, weight_decay=1e-3, seed=SEED + 2)
                th_mb = float(np.quantile(mb.predict(Xva[yb_va == 0]), 0.95))
                qmb, qms8, qm2c = mb.quantize_int8(), ms8.quantize_int8(), m2c.quantize_int8()

                def _eval_mlp(Xin, d_yb, d_s8, d_q4, d_c2, d_xy, qt="fp32"):
                    ma = d_yb == 1
                    if qt == "fp32":
                        pb, ps, pc = mb.predict(Xin), ms8.predict(Xin[ma]), m2c.predict(Xin[ma])
                    else:
                        pb, ps, pc = mb.predict_int8_sim(Xin, qmb), ms8.predict_int8_sim(Xin[ma], qms8), m2c.predict_int8_sim(Xin[ma], qm2c)
                    bm = eval_bin_score(pb, d_yb, th_mb)
                    sm = compute_s8_metrics(ps, d_xy[ma], d_s8[ma], d_q4[ma])
                    b2 = float(balanced_accuracy_score(d_c2[ma], (pc >= 0.5).astype(int)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": float("nan"), "bal2": b2}

                for lbl, Xin, dk in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                    d = data_raw[dk]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "MLP_budgeted", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_mlp(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"], "fp32")})
                for sname in eval_splits:
                    src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d = data_raw[src]
                    mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                    for qt in ("fp32", "int8_sim"):
                        ms = [_eval_mlp(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy_m"][mk], qt) for dr in X_te_mc[src]]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "MLP_budgeted", "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 4. SharedEquivCircCNN (H=8 primary, plus H=12 on Ens_M_r32!) ---
                Rtr = make_ring_tensor(Xtr, proto)
                Rva = make_ring_tensor(Xva, proto)
                sh_cfgs = [("CircCNN_shared_H8", 8)]
                if pp_name == "Ens_M_r32":
                    sh_cfgs.append(("CircCNN_shared_H12", 12))

                for m_lbl, h_dim in sh_cfgs:
                    net = SharedEquivCircCNN(24, H1=h_dim, H2=h_dim, Hh=8, k=3, include_xy=True, seed=SEED)
                    hist = net.fit(
                        Rtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
                        Rva, yb_va, c2_va, s8_va, xy_va_n,
                        epochs=75, batch_size=64, lr=4e-3, weight_decay=5e-4,
                        w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, seed=SEED,
                    )
                    if snr_db == SNRS_DB[1] and pp_name == "Ens_M_r32":
                        for rh in hist:
                            curve_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, **rh})
                    p_va_b = net.predict(Rva)["bin"]
                    th_v95 = float(np.quantile(p_va_b[yb_va == 0], 0.95))
                    th_conf = conformal_quantile(p_va_b[yb_va == 0], alpha=0.05)
                    nm_va = yb_va == 0
                    va_sh = data_raw["M_val"]["shape_id"][nm_va]
                    th_shmax = float(np.max([np.quantile(p_va_b[nm_va][va_sh == sid], 0.95) for sid in np.unique(va_sh)]))
                    qnet = net.quantize_int8()

                    def _eval_sh(Xin, d_yb, d_s8, d_q4, d_c2, d_xy, qt="fp32"):
                        Rin = make_ring_tensor(Xin, proto)
                        ma = d_yb == 1
                        out = net.predict(Rin) if qt == "fp32" else net.predict_int8_sim(Rin, qnet)
                        bm = eval_bin_score(out["bin"], d_yb, th_v95)
                        sm = compute_s8_metrics(out["s8"][ma], d_xy[ma], d_s8[ma], d_q4[ma])
                        lm = compute_loc_metrics(out["xy"][ma] * R_REF_MEAN_M, d_xy[ma], d_s8[ma], d_q4[ma])
                        b2 = float(balanced_accuracy_score(d_c2[ma], (out["2cls"][ma] >= 0.5).astype(int)))
                        return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                    for lbl, Xin, dk in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                        d = data_raw[dk]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_sh(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"], "fp32")})
                    for sname in eval_splits:
                        src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                        d = data_raw[src]
                        mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                        for qt in ("fp32", "int8_sim"):
                            ms = [_eval_sh(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy_m"][mk], qt) for dr in X_te_mc[src]]
                            exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                    # OOD Specificity vs Recall calibration (strictly on M_val nulls!)
                    if m_lbl == "CircCNN_shared_H8":
                        for cname, th_u in [("val_th_95", th_v95), ("conformal_95", th_conf), ("shape_max95_Mval", th_shmax)]:
                            for sn in ("M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                                d = data_raw[sn]
                                if sn == "M_val":
                                    ms = [eval_bin_score(p_va_b, d["y_bin"], th_u)]
                                else:
                                    ms = [eval_bin_score(net.predict(make_ring_tensor(dr, proto))["bin"], d["y_bin"], th_u) for dr in X_te_mc[sn]]
                                cal_rows.append({
                                    "protocol": proto, "snr_db": snr_db, "projector": pp_name, "model": m_lbl,
                                    "calibration": cname, "split": sn, "n_mc": len(ms),
                                    "auroc": round(float(np.mean([m["auroc"] for m in ms])), 5),
                                    "recall_at_th": round(float(np.mean([m["recall_at_th"] for m in ms])), 5),
                                    "actual_spec": round(float(np.mean([m["actual_spec"] for m in ms])), 5),
                                    "th_val": round(float(th_u), 5),
                                })

                    # --- Exp 3: rank1_detrend with allow_blind_batch_svd=False & disjoint cal_frames (K=8,16) ---
                    if m_lbl == "CircCNN_shared_H8" and pp_name == "Ens_M_r32" and snr_db in (SNRS_DB[1], SNRS_DB[2]):
                        u_raw = make_smooth_dipole_axis_real(M_real)
                        u_pperp = proj.apply(u_raw)
                        u_pperp /= max(float(np.linalg.norm(u_pperp)), 1e-15)
                        sig_w = 10.0 ** (-snr_db / 20.0)
                        drng = np.random.default_rng(SEED + 9000 + int(snr_db) + (0 if proto == "opp_unique_d8" else 5))
                        null_val_p = Xp["M_val"][yb_va == 0]
                        null_val_r = data_raw["M_val"][proto][yb_va == 0]
                        for space in ("post_pperp", "pre_pperp"):
                            u_true = u_pperp if space == "post_pperp" else u_raw
                            for alpha in (0.0, 2.0, 4.0):
                                for sn in ("test_OOD_shape", "test_OOD_thick"):
                                    d = data_raw[sn]
                                    base_te = Xp[sn] if space == "post_pperp" else d[proto]
                                    base_va = null_val_p if space == "post_pperp" else null_val_r
                                    acc_m: Dict[str, List[dict]] = {m: [] for m in ("raw", "blind_ctrl_warn", "cal_K8", "cal_K16")}
                                    cos_m: Dict[str, List[float]] = {m: [] for m in ("blind_ctrl_warn", "cal_K8", "cal_K16")}
                                    emp_rs = []
                                    for mc_i in range(N_MC_TEST):
                                        n_te = add_white_noise(np.zeros_like(base_te), snr_db, drng)
                                        amp_te = drng.normal(0.0, alpha * sig_w, size=(base_te.shape[0], 1))
                                        drift_te = amp_te * u_true[None, :]
                                        if mc_i == 0 and sn == "test_OOD_shape":
                                            emp_rs.append(empirical_mean_corr(n_te + drift_te))
                                        X_te_d = base_te + n_te + drift_te

                                        # Disjoint K=16 null calibration frames from M_val nulls!
                                        idx_c = drng.choice(len(base_va), size=16, replace=False)
                                        n_c = add_white_noise(np.zeros((16, M_real)), snr_db, drng)
                                        amp_c = drng.normal(0.0, alpha * sig_w, size=(16, 1))
                                        X_cal16 = base_va[idx_c] + n_c + amp_c * u_true[None, :]

                                        # (a) raw
                                        Xp_raw = X_te_d if space == "post_pperp" else proj.apply(X_te_d)
                                        acc_m["raw"].append(_eval_sh(Xp_raw, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"], "fp32"))
                                        # (b) blind SVD negative control (expect UserWarning!)
                                        with warnings.catch_warnings():
                                            warnings.simplefilter("ignore", UserWarning)
                                            Xd_bl, u_bl = rank1_detrend(X_te_d, cal_frames=None, allow_blind_batch_svd=True)
                                        cos_m["blind_ctrl_warn"].append(abs(float(np.dot(u_bl, u_true))))
                                        Xp_bl = Xd_bl if space == "post_pperp" else proj.apply(Xd_bl)
                                        acc_m["blind_ctrl_warn"].append(_eval_sh(Xp_bl, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"], "fp32"))
                                        # (c) disjoint cal_frames with allow_blind_batch_svd=False!
                                        for K in (8, 16):
                                            mk_k = f"cal_K{K}"
                                            Xd_c, u_c = rank1_detrend(X_te_d, cal_frames=X_cal16[:K], allow_blind_batch_svd=False)
                                            cos_m[mk_k].append(abs(float(np.dot(u_c, u_true))))
                                            Xp_c = Xd_c if space == "post_pperp" else proj.apply(Xd_c)
                                            acc_m[mk_k].append(_eval_sh(Xp_c, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy_m"], "fp32"))

                                    if emp_rs:
                                        exp3_corr_log.append({"protocol": proto, "snr_db": snr_db, "space": space, "alpha_x": alpha, "emp_mean_r": round(float(np.mean(emp_rs)), 4)})
                                    for meth in ("raw", "blind_ctrl_warn", "cal_K8", "cal_K16"):
                                        ml = acc_m[meth]
                                        exp3_rows.append({
                                            "protocol": proto, "projector": pp_name, "snr_db": snr_db, "space": space,
                                            "model": m_lbl, "split": sn, "alpha_x": alpha, "method": meth, "n_mc": N_MC_TEST,
                                            "mean_abs_cos_u": round(float(np.mean(cos_m[meth])), 4) if meth in cos_m else float("nan"),
                                            **{k: round(float(np.nanmean([m[k] for m in ml])), 5) for k in ml[0]},
                                        })

                print(f"  Done proto={proto:13s} P_perp={pp_name:10s} SNR={snr_db:4.0f}dB (elapsed={time.perf_counter()-t_exp2:.1f}s)", flush=True)

    # Save matched opp_unique_d8 vs skip5_d6 side-by-side table (CircCNN_shared_H8, both H0_r32 & Ens_M_r32!)
    idx2 = {(r["protocol"], r["projector"], r["snr_db"], r["model"], r["quant"], r["split"]): r for r in exp2_rows}
    matched_rows = []
    for pp_name in ("H0_r32", "Ens_M_r32"):
        for snr_db in SNRS_DB:
            for model in ("CircCNN_shared_H8", "MLP_budgeted", "LogReg_Ridge", "TinyGN_grid96_k12"):
                for sn in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                    ro = idx2.get(("opp_unique_d8", pp_name, snr_db, model, "fp32", sn))
                    rs = idx2.get(("skip5_d6", pp_name, snr_db, model, "fp32", sn))
                    if ro and rs:
                        matched_rows.append({
                            "projector": pp_name, "snr_db": snr_db, "model": model, "split": sn,
                            "opp8_auroc": round(ro["auroc"], 5), "skip5_auroc": round(rs["auroc"], 5), "d_auroc_s5_minus_o8": round(rs["auroc"] - ro["auroc"], 5),
                            "opp8_sec8": round(ro["sec8"], 5), "skip5_sec8": round(rs["sec8"], 5), "d_sec8_s5_minus_o8": round(rs["sec8"] - ro["sec8"], 5),
                            "opp8_pe_r": round(ro["pe_r_med"], 5) if np.isfinite(ro["pe_r_med"]) else "",
                            "skip5_pe_r": round(rs["pe_r_med"], 5) if np.isfinite(rs["pe_r_med"]) else "",
                            "opp8_bal2": round(ro["bal2"], 5) if np.isfinite(ro["bal2"]) else "",
                            "skip5_bal2": round(rs["bal2"], 5) if np.isfinite(rs["bal2"]) else "",
                        })

    # Exact fp32 -> int8_sim deltas straight from CSV rows
    quant_deltas = {}
    for m_name in ("CircCNN_shared_H8", "CircCNN_shared_H12", "MLP_budgeted", "TinyGN_grid96_k12"):
        da = {"auroc": [], "sec8": [], "pe_r_med": [], "bal2": []}
        for key, rq in idx2.items():
            if key[3] != m_name or key[4] != "int8_sim":
                continue
            rf = idx2.get((key[0], key[1], key[2], key[3], "fp32", key[5]))
            if rf is None:
                continue
            for mk in da:
                if np.isfinite(rf.get(mk, np.nan)) and np.isfinite(rq.get(mk, np.nan)):
                    da[mk].append(abs(float(rq[mk]) - float(rf[mk])))
        quant_deltas[m_name] = {k: (round(max(v), 5) if v else None) for k, v in da.items()}

    write_csv(OUT_DIR / "results" / "exp2_3d_all_splits_metrics.csv", exp2_rows)
    write_csv(OUT_DIR / "results" / "exp2_3d_matched_pperp_opp_vs_skip.csv", matched_rows)
    write_csv(OUT_DIR / "results" / "exp2_3d_ood_spec_recall.csv", cal_rows)
    write_csv(OUT_DIR / "results" / "exp2_3d_tinyml_budget_and_quant.csv", budget_rows)
    write_csv(OUT_DIR / "results" / "exp2_3d_learning_curves.csv", curve_rows)
    write_csv(OUT_DIR / "results" / "exp3_3d_rank1_cal_frames.csv", exp3_rows)

    # Save compact integer slices JSON for plotting
    slices_json = {
        k: {
            "xy": v["xy"].tolist(),
            "xz": v["xz"].tolist(),
            "xs": [round(float(x), 2) for x in v["xs"]],
            "ys": [round(float(x), 2) for x in v["ys"]],
            "zs": [round(float(x), 2) for x in v["zs"]],
            "z_belt": float(v["z_belt"]),
        }
        for k, v in plot_slices.items()
    }
    np_slices_path.write_text(json.dumps(slices_json), encoding="utf-8")

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    summary = {
        "scope_labels": [
            "3D_PARAMETRIC_4LAYER_FVM_CEM",
            "VOXEL_SPACING_5.0MM",
            "3888381_MSH_NOT_PRESENT_LOCALLY",
            "SYNTHETIC_MULTI_ANATOMY_PROXIES",
            "APPROX_DIGITIZED",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
            "PARAMETRIC_MIXING_BRACKET",
            "NEEDS_MANUAL_CITATION_CHECK",
            "PARAMETRIC_PLACEHOLDER_CLOTTED_EPS_R_5000",
            "ESTIMATED_INT8_BYTES",
            "SIMULATED_INT8_EVAL",
            "DESKTOP_CPU_TIMING_ONLY",
        ],
        "seed": SEED,
        "has_numba": HAS_NUMBA,
        "spacing_mm": SPACING_MM,
        "wall_time_prep_s": round(t_prep_s, 2),
        "wall_time_data_gen_s": round(t_gen_s, 2),
        "wall_time_exp2_exp3_s": round(time.perf_counter() - t_exp2, 2),
        "wall_time_total_s": round(time.perf_counter() - t_start, 2),
        "max_rss_mib": round(rss_mib, 1),
        "solver_invariants": {
            "max_sym_err": max_sym,
            "max_recip_err": max_recip,
            "max_gauge_err": max_gauge,
            "fallback_count": fallback_total,
            "skull_watertight_violations": skull_viol_total,
        },
        "adjoint_null_parity_3draws": null_parity,
        "shared_circcnn_checks": checks,
        "rank1_blind_guard_raises_value_error": guard_ok,
        "min_test_to_train_3d_dist_mm": round(min_d_mm, 3),
        "rho_min": RHO_MIN,
        "rho_max": RHO_MAX,
        "r_inc_mm_range": [R_INC_MM_LO, R_INC_MM_HI],
        "n_mc_test": N_MC_TEST,
        "snr_dist_M_val_Ens_M_r32": snr_dist,
        "snrs_db": list(SNRS_DB),
        "chance_baselines": {"binary_auroc": 0.5, "2class_bal_acc": 0.5, "sector8": 0.125, "quad4": 0.25},
        "shape_counts": {k: len(v) for k, v in fams.items()},
        "split_counts": {sn: {"total": len(lst), "anom": int(sum(it["is_anom"] for _, it in lst)), "null": int(sum(1 - it["is_anom"] for _, it in lst))} for sn, lst in split_items.items()},
        "quant_deltas_max_abs_from_csv": quant_deltas,
        "exp3_emp_corr_log": exp3_corr_log,
        "footprint_shared_H8": fp_sh8,
        "footprint_shared_H12": fp_sh12,
    }
    (OUT_DIR / "results" / "stage3d_multi_anatomy_3d_fvm_check_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Total wall time: {summary['wall_time_total_s']:.1f}s ({summary['wall_time_total_s']/60:.2f} min), max RSS: {rss_mib:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
