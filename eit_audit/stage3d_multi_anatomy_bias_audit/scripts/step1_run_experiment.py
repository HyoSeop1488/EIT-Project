"""Opsi B: Multi-Anatomy 2D Complex CEM Shape-Bias & Skull-Thickness Generalization Audit.

PHYSICAL SCOPE:
  - 2D_4LAYER_CEM_HZ_1M (NOT 3D)
  - SYNTHETIC_MULTI_ANATOMY_PROXIES
  - hem_clot: configs/dielectric_params.json (sigma=0.07942 S/m Yang 2016/2017; eps_r=5000.0 PARAMETRIC_PLACEHOLDER)
  - gbm, edema: PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK
  - Bytes/quant/timing: ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL, DESKTOP_CPU_TIMING_ONLY

Read-only reuse of src/ modules. Zero writes outside eit_audit/stage3d_multi_anatomy_bias_audit/.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from anatomy_common import (
    EquivCircCNN,
    HeadSpec,
    TinyMLP,
    brain_radius_m,
    build_parametric_head_mesh,
    head_bg_admittivities,
    load_dielectric_config,
    make_ring_tensor,
    outer_radius,
    verify_all_custom_gradients,
)
from src.cem_2d import ComplexCEMForward, add_complex_inclusion, angle_to_sector8, extract_voltages
from src.protocols import build_protocol_pairs
from src.robust_pperp import ProjectorSpec, mat_to_real, rank1_detrend, to_real
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    build_polar_grid_projector_from_mesh,
    build_weighted_tikh_svd,
    centroid_from_ds,
    compress_projector_svd,
    eval_svd_int8_sim,
    gcv_and_lcurve,
    projector_from_svd,
)

SEED = 42
PROTOCOLS = ("opp_unique_d8", "skip5_d6")
SNRS_DB = (60.0, 68.0, 75.0)
RHO_MIN = 0.15   # Matched across ALL train/val/test_* splits (fixes Phase 3C r_min_deep mismatch!)
RHO_MAX = 0.72
R_INC_MM_LO = 10.0
R_INC_MM_HI = 15.5
N_MC_TEST = 20
N_WORKERS = 6

# Fixed reference anatomy H0
H0_BASE = dict(
    a=0.095, b=0.081,
    c2=0.030, s2=-0.020, c3=0.025, s3=0.015,
    t_scalp_rel=0.150, t_skull_rel=0.090, t_csf_rel=0.040,
    sk2=0.120, ss2=-0.080, rot_deg=0.0,
)

PAIRS = {p: build_protocol_pairs(p, 16, rel_order=True) for p in PROTOCOLS}


def make_head_families(rng: np.random.Generator) -> Dict[str, List[HeadSpec]]:
    """Construct strictly disjoint head shape families."""
    h0_s = HeadSpec("H0", "S_ref", **H0_BASE, fine=False)
    h0_id = HeadSpec("H0_fine", "test_ID", **H0_BASE, fine=True)

    # Regime M train: 24 distinct shapes (coarse)
    m_tr = []
    for i in range(24):
        a = float(rng.uniform(0.088, 0.104))
        ar = float(rng.uniform(1.06, 1.32))
        b = a / ar
        m_tr.append(HeadSpec(
            f"M_tr_{i:02d}", "M_train",
            a=a, b=b,
            c2=float(rng.uniform(-0.06, 0.06)),
            s2=float(rng.uniform(-0.06, 0.06)),
            c3=float(rng.uniform(-0.045, 0.045)),
            s3=float(rng.uniform(-0.045, 0.045)),
            t_scalp_rel=float(rng.uniform(0.090, 0.180)),
            t_skull_rel=float(rng.uniform(0.065, 0.120)),
            t_csf_rel=float(rng.uniform(0.025, 0.060)),
            sk2=float(rng.uniform(-0.22, 0.22)),
            ss2=float(rng.uniform(-0.22, 0.22)),
            rot_deg=float(rng.uniform(-10.0, 10.0)),
            fine=False,
        ))

    # Regime M val: 6 distinct unseen shapes inside M bracket (coarse)
    m_va = []
    for i in range(6):
        a = float(rng.uniform(0.089, 0.103))
        ar = float(rng.uniform(1.07, 1.30))
        b = a / ar
        m_va.append(HeadSpec(
            f"M_va_{i:02d}", "M_val",
            a=a, b=b,
            c2=float(rng.uniform(-0.055, 0.055)),
            s2=float(rng.uniform(-0.055, 0.055)),
            c3=float(rng.uniform(-0.04, 0.04)),
            s3=float(rng.uniform(-0.04, 0.04)),
            t_scalp_rel=float(rng.uniform(0.095, 0.175)),
            t_skull_rel=float(rng.uniform(0.068, 0.118)),
            t_csf_rel=float(rng.uniform(0.027, 0.058)),
            sk2=float(rng.uniform(-0.20, 0.20)),
            ss2=float(rng.uniform(-0.20, 0.20)),
            rot_deg=float(rng.uniform(-9.0, 9.0)),
            fine=False,
        ))

    # test_OOD_shape: 8 extreme/unseen shapes (mean thickness matched to H0!)
    ood_sh = []
    ar_list = [1.02, 1.04, 1.35, 1.39, 1.42, 1.03, 1.37, 1.41]
    for i, ar in enumerate(ar_list):
        a = float(rng.uniform(0.090, 0.104))
        b = a / ar
        sgn = 1.0 if i % 2 == 0 else -1.0
        ood_sh.append(HeadSpec(
            f"OOD_sh_{i:02d}", "test_OOD_shape",
            a=a, b=b,
            c2=float(sgn * rng.uniform(0.068, 0.092)),
            s2=float(-sgn * rng.uniform(0.065, 0.088)),
            c3=float(-sgn * rng.uniform(0.050, 0.070)),
            s3=float(sgn * rng.uniform(0.048, 0.068)),
            t_scalp_rel=0.150, t_skull_rel=0.090, t_csf_rel=0.040,  # matched to H0!
            sk2=float(sgn * rng.uniform(0.26, 0.34)),
            ss2=float(-sgn * rng.uniform(0.24, 0.32)),
            rot_deg=float(rng.choice([-12.0, 12.0, -8.0, 8.0])),
            fine=True,
        ))

    # test_OOD_thick: 6 out-of-range skull/scalp thicknesses (outside Regime M bracket!)
    ood_th = []
    thick_defs = [
        (0.058, 0.040, 0.022),  # ultra-thin
        (0.068, 0.046, 0.024),
        (0.074, 0.052, 0.025),
        (0.195, 0.135, 0.058),  # ultra-thick
        (0.212, 0.150, 0.065),
        (0.228, 0.162, 0.070),
    ]
    for i, (tsc, tsk, tcs) in enumerate(thick_defs):
        ood_th.append(HeadSpec(
            f"OOD_th_{i:02d}", "test_OOD_thick",
            a=H0_BASE["a"], b=H0_BASE["b"],
            c2=H0_BASE["c2"], s2=H0_BASE["s2"],
            c3=H0_BASE["c3"], s3=H0_BASE["s3"],
            t_scalp_rel=tsc, t_skull_rel=tsk, t_csf_rel=tcs,
            sk2=H0_BASE["sk2"], ss2=H0_BASE["ss2"], rot_deg=0.0,
            fine=True,
        ))

    # test_OOD_rot: H0 fine rotated by +22.5 (exact 1-el shift) and -15 / +15 (off-grid)
    ood_rot = [
        HeadSpec("OOD_rot_p22p5", "test_OOD_rot_1el", **{**H0_BASE, "rot_deg": 22.5}, fine=True),
        HeadSpec("OOD_rot_m15", "test_OOD_rot_offgrid", **{**H0_BASE, "rot_deg": -15.0}, fine=True),
        HeadSpec("OOD_rot_p15", "test_OOD_rot_offgrid", **{**H0_BASE, "rot_deg": 15.0}, fine=True),
    ]
    return {
        "H0": [h0_s],
        "M_train": m_tr,
        "M_val": m_va,
        "test_ID": [h0_id],
        "test_OOD_shape": ood_sh,
        "test_OOD_thick": ood_th,
        "test_OOD_rot": ood_rot,
    }


def _sample_bg_variant(spec: HeadSpec, rng: np.random.Generator, mild: bool = True) -> HeadSpec:
    s_lo, s_hi = (0.94, 1.06) if mild else (0.85, 1.15)
    sk_lo, sk_hi = (0.90, 1.10) if mild else (0.75, 1.25)
    return HeadSpec(
        **{
            **spec.to_dict(),
            "wm_scale": float(rng.uniform(s_lo, s_hi)),
            "skull_scale": float(rng.uniform(sk_lo, sk_hi)),
            "scalp_scale": float(rng.uniform(s_lo, s_hi)),
            "csf_scale": float(rng.uniform(0.95, 1.05)),
            "z_scale": float(rng.uniform(0.92, 1.08)),
        }
    )


def _sample_lesion_sample(spec: HeadSpec, split_tag: str, rng: np.random.Generator, forbidden_xy: np.ndarray | None, min_sep_m: float = 0.0015):
    """Sample lesion strictly within matched [RHO_MIN, RHO_MAX] * R_brain(theta)."""
    for _ in range(200):
        th = float(rng.uniform(0.0, 2.0 * np.pi))
        # Area-uniform radial sampling within [RHO_MIN, RHO_MAX]
        rho = float(np.sqrt(rng.uniform(RHO_MIN ** 2, RHO_MAX ** 2)))
        rb = float(brain_radius_m(th, spec))
        r_phys = rho * rb
        cx = r_phys * float(np.cos(th))
        cy = r_phys * float(np.sin(th))
        if forbidden_xy is not None and len(forbidden_xy) > 0:
            d2 = (forbidden_xy[:, 0] - cx) ** 2 + (forbidden_xy[:, 1] - cy) ** 2
            if float(np.min(d2)) < min_sep_m ** 2:
                continue
        r_inc_m = float(rng.uniform(R_INC_MM_LO, R_INC_MM_HI) * 1e-3)
        r_inc_m = min(r_inc_m, 0.96 * max(rb - r_phys, 0.006))
        u = float(rng.random())
        if u < 0.50:
            p_type = "hem_clot"
            y_2cls = 0
        elif u < 0.75:
            p_type = "gbm"
            y_2cls = 1
        else:
            p_type = "edema"
            y_2cls = 1
        sig_mult = float(rng.uniform(0.90, 1.10))
        er_mult = float(rng.uniform(0.90, 1.10))
        # Normalized coords by mean brain radius (~0.064 m) or (a*rb_mean, b*rb_mean)
        return {
            "split": split_tag,
            "shape_id": spec.shape_id,
            "is_anom": 1,
            "p_type": p_type,
            "y_2cls": y_2cls,
            "cx": cx,
            "cy": cy,
            "r_inc_m": r_inc_m,
            "rho": rho,
            "theta_rad": th,
            "sector8": angle_to_sector8(cx, cy),
            "quad4": int(np.floor(np.mod(np.degrees(th), 360.0) / 90.0)) % 4,
            "sig_mult": sig_mult,
            "er_mult": er_mult,
            "spec_dict": spec.to_dict(),
            "jitter_deg": None,
            "z_jit_rel": None,
        }
    raise RuntimeError(f"Could not sample disjoint lesion for {split_tag}")


def _sample_null_sample(spec: HeadSpec, split_tag: str, rng: np.random.Generator):
    return {
        "split": split_tag,
        "shape_id": spec.shape_id,
        "is_anom": 0,
        "p_type": "normal",
        "y_2cls": -1,
        "cx": 0.0,
        "cy": 0.0,
        "r_inc_m": 0.0,
        "rho": 0.0,
        "theta_rad": 0.0,
        "sector8": -1,
        "quad4": -1,
        "sig_mult": 1.0,
        "er_mult": 1.0,
        "spec_dict": spec.to_dict(),
        "jitter_deg": rng.normal(0.0, 0.25, size=16).tolist(),
        "z_jit_rel": rng.normal(0.0, 0.05, size=16).tolist(),
    }


def _solve_chunk(args: Tuple[List[dict], dict]):
    """Worker: solve exact nonlinear complex 2D CEM for a chunk of samples grouped by mesh."""
    items, diel = args
    mesh_cache: Dict[str, Tuple] = {}
    out_opp = np.empty((len(items), 192), dtype=np.float64)
    out_s5 = np.empty((len(items), 384), dtype=np.float64)
    n_el_inc = np.zeros(len(items), dtype=np.int32)

    for idx, it in enumerate(items):
        sd = it["spec_dict"]
        spec = HeadSpec(**sd)
        # Cache baseline mesh & reference voltages by (shape_id, bg scales rounded to full float)
        key = (
            spec.shape_id, spec.wm_scale, spec.skull_scale, spec.scalp_scale,
            spec.csf_scale, spec.z_scale, spec.fine,
        )
        if key not in mesh_cache:
            mesh = build_parametric_head_mesh(spec)
            fwd = ComplexCEMForward(mesh)
            g1, g2 = head_bg_admittivities(mesh, spec, diel)
            z1 = diel["z1"] * spec.z_scale
            z2 = diel["z2"] * spec.z_scale
            _, U1r, _ = fwd.solve_basis(g1, z1)
            _, U2r, _ = fwd.solve_basis(g2, z2)
            v1o, v2o = extract_voltages(U1r, PAIRS["opp_unique_d8"]), extract_voltages(U2r, PAIRS["opp_unique_d8"])
            v1s, v2s = extract_voltages(U1r, PAIRS["skip5_d6"]), extract_voltages(U2r, PAIRS["skip5_d6"])
            mesh_cache[key] = (
                mesh, fwd, g1, g2, z1, z2,
                v2o / v1o, float(np.linalg.norm(v2o)),
                v2s / v1s, float(np.linalg.norm(v2s)),
            )
        mesh, fwd, g1, g2, z1, z2, co, no, cs, ns = mesh_cache[key]

        if it["is_anom"] == 1:
            (s1, e1), (s2, e2) = diel["lesions"][it["p_type"]]
            s1, s2 = s1 * it["sig_mult"], s2 * it["sig_mult"]
            e1, e2 = e1 * it["er_mult"], e2 * it["er_mult"]
            d2 = (mesh.tri_centroid[:, 0] - it["cx"]) ** 2 + (mesh.tri_centroid[:, 1] - it["cy"]) ** 2
            cnt = int(np.sum((d2 <= it["r_inc_m"] ** 2) & (mesh.tri_region == 0)))
            n_el_inc[idx] = cnt
            if cnt < 1:
                raise RuntimeError(f"Zero-triangle inclusion in {it['shape_id']} at r={it['r_inc_m']*1e3:.2f} mm")
            g1p = add_complex_inclusion(g1, mesh, it["cx"], it["cy"], it["r_inc_m"], s1, e1, diel["f1"], 0)
            g2p = add_complex_inclusion(g2, mesh, it["cx"], it["cy"], it["r_inc_m"], s2, e2, diel["f2"], 0)
            _, U1p, _ = fwd.solve_basis(g1p, z1)
            _, U2p, _ = fwd.solve_basis(g2p, z2)
        else:
            d_ang = np.deg2rad(np.asarray(it["jitter_deg"], dtype=np.float64))
            dz = np.asarray(it["z_jit_rel"], dtype=np.float64)
            mj = build_parametric_head_mesh(spec, delta_angles_rad=d_ang)
            fj = ComplexCEMForward(mj)
            gj1, gj2 = head_bg_admittivities(mj, spec, diel)
            zj1 = z1 * np.maximum(1.0 + dz, 0.5)
            zj2 = z2 * np.maximum(1.0 + dz, 0.5)
            _, U1p, _ = fj.solve_basis(gj1, zj1)
            _, U2p, _ = fj.solve_basis(gj2, zj2)

        ddv_o = (extract_voltages(U2p, PAIRS["opp_unique_d8"]) - co * extract_voltages(U1p, PAIRS["opp_unique_d8"])) / no
        ddv_s = (extract_voltages(U2p, PAIRS["skip5_d6"]) - cs * extract_voltages(U1p, PAIRS["skip5_d6"])) / ns
        out_opp[idx] = to_real(ddv_o)
        out_s5[idx] = to_real(ddv_s)

    return out_opp, out_s5, n_el_inc


def solve_split_parallel(items: List[dict], diel: dict, n_workers: int = N_WORKERS):
    if not items:
        return np.zeros((0, 192)), np.zeros((0, 384)), np.zeros(0, dtype=np.int32)
    chunks = [items[i::n_workers] for i in range(n_workers)]
    # Keep original order
    idxs = [list(range(i, len(items), n_workers)) for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_solve_chunk, [(c, diel) for c in chunks]))
    X_opp = np.empty((len(items), 192), dtype=np.float64)
    X_s5 = np.empty((len(items), 384), dtype=np.float64)
    n_inc = np.empty(len(items), dtype=np.int32)
    for ii, (xo, xs, ni) in zip(idxs, results):
        X_opp[ii] = xo
        X_s5[ii] = xs
        n_inc[ii] = ni
    return X_opp, X_s5, n_inc


def build_nuisance_projector_2d(specs: List[HeadSpec], diel: dict, proto: str, rank: int = 24) -> ProjectorSpec:
    """Build real-stacked 2D FD nuisance projector strictly from training head spec(s)."""
    pairs = PAIRS[proto]
    F_blocks = []
    dth = np.deg2rad(0.25)
    dzr = 0.05
    for spec in specs:
        mesh = build_parametric_head_mesh(spec)
        fwd = ComplexCEMForward(mesh)
        g1, g2 = head_bg_admittivities(mesh, spec, diel)
        z1, z2 = diel["z1"] * spec.z_scale, diel["z2"] * spec.z_scale
        _, U1b, _ = fwd.solve_basis(g1, z1)
        _, U2b, _ = fwd.solve_basis(g2, z2)
        v1b = extract_voltages(U1b, pairs)
        v2b = extract_voltages(U2b, pairs)
        c_b = (v2b / v1b)[:, None]
        n2 = float(np.linalg.norm(v2b))
        cols = []
        for l in range(16):
            da = np.zeros(16)
            da[l] = dth
            mp = build_parametric_head_mesh(spec, delta_angles_rad=da)
            fp = ComplexCEMForward(mp)
            _, U1p, _ = fp.solve_basis(g1, z1)
            _, U2p, _ = fp.solve_basis(g2, z2)
            ddv_t = (extract_voltages(U2p, pairs) - c_b[:, 0] * extract_voltages(U1p, pairs)) / n2
            cols.append(to_real(ddv_t))
        for l in range(16):
            zv1 = np.full(16, z1, dtype=np.complex128)
            zv2 = np.full(16, z2, dtype=np.complex128)
            zv1[l] *= (1.0 + dzr)
            zv2[l] *= (1.0 + dzr)
            _, U1z, _ = fwd.solve_basis(g1, zv1)
            _, U2z, _ = fwd.solve_basis(g2, zv2)
            ddv_z = (extract_voltages(U2z, pairs) - c_b[:, 0] * extract_voltages(U1z, pairs)) / n2
            cols.append(to_real(ddv_z))
        F_blocks.append(np.column_stack(cols))
    F_mat = np.hstack(F_blocks) / np.sqrt(len(F_blocks))
    U, s, _ = np.linalg.svd(F_mat, full_matrices=False)
    r = min(rank, U.shape[1])
    return ProjectorSpec(f"pperp_r{r}_n{len(F_blocks)}", "hard", U[:, :r].copy(), s[:r].copy(), 0.0, float(r), "2d_fd")


def add_white_noise(X: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add real-stacked white Gaussian noise with E[||n||_2] ≈ 10^(-snr_db/20)."""
    sigma_elem = (10.0 ** (-snr_db / 20.0)) / np.sqrt(X.shape[1])
    return X + rng.normal(0.0, sigma_elem, size=X.shape)


def add_smooth_dipole_drift(X: np.ndarray, snr_db: float, alpha: float, rng: np.random.Generator, proto: str) -> np.ndarray:
    """True additive rank-1 smooth dipole drift (fixed sigma_white, zero variance-scaling confound!)."""
    sigma_white = 10.0 ** (-snr_db / 20.0)
    M = X.shape[1] // 2
    n_exc = 8 if proto == "opp_unique_d8" else 16
    ex_ang = np.arange(n_exc, dtype=np.float64) * (2.0 * np.pi / 16.0)
    out = X.copy()
    for i in range(X.shape[0]):
        phi_d = float(rng.uniform(0.0, 2.0 * np.pi))
        u_blk = np.cos(ex_ang - phi_d)
        u_ch = np.repeat(u_blk, 12)
        u_ch /= max(float(np.linalg.norm(u_ch)), 1e-15)
        amp = float(rng.normal(0.0, alpha * sigma_white))
        ph_c = float(rng.uniform(0.0, 2.0 * np.pi))
        out[i, :M] += amp * np.cos(ph_c) * u_ch
        out[i, M:] += amp * np.sin(ph_c) * u_ch
    return out


def compute_loc_metrics(pred_xy: np.ndarray, true_xy: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray, r_ref: float = 0.064):
    """Compute Sec8, Sec8±1, Quad4, MAE deg, and median PE/R."""
    ang_p = np.mod(np.degrees(np.arctan2(pred_xy[:, 1], pred_xy[:, 0])), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy[:, 1], true_xy[:, 0])), 360.0)
    s8_p = (np.floor(ang_p / 45.0).astype(int)) % 8
    q4_p = (np.floor(ang_p / 90.0).astype(int)) % 4
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_err = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(ang_p - ang_t)))))
    pe_r = np.linalg.norm(pred_xy - true_xy, axis=1) / r_ref
    return {
        "sec8": float(np.mean(d_sec == 0)),
        "sec8_pm1": float(np.mean(d_sec <= 1)),
        "quad4": float(np.mean(q4_p == true_q4)),
        "mae_deg": float(np.mean(ang_err)),
        "pe_r_med": float(np.median(pe_r)),
    }


def compute_s8_class_metrics(probs: np.ndarray, true_xy: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray):
    s8_p = np.argmax(probs, axis=1)
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_c = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)
    c_vec = probs @ np.cos(ang_c)
    s_vec = probs @ np.sin(ang_c)
    ang_p = np.mod(np.degrees(np.arctan2(s_vec, c_vec)), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy[:, 1], true_xy[:, 0])), 360.0)
    q4_p = (np.floor(ang_p / 90.0).astype(int)) % 4
    ang_err = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(ang_p - ang_t)))))
    return {
        "sec8": float(np.mean(d_sec == 0)),
        "sec8_pm1": float(np.mean(d_sec <= 1)),
        "quad4": float(np.mean(q4_p == true_q4)),
        "mae_deg": float(np.mean(ang_err)),
    }


def eval_binary_at_val_th(scores: np.ndarray, y: np.ndarray, th_val: float) -> dict:
    auroc = float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else float("nan")
    pred = (scores >= th_val).astype(int)
    pos = y == 1
    neg = y == 0
    rec = float(np.mean(pred[pos] == 1)) if np.any(pos) else float("nan")
    spec = float(np.mean(pred[neg] == 0)) if np.any(neg) else float("nan")
    return {"auroc": auroc, "recall_at_th": rec, "actual_spec": spec}


def build_tinygn_2d_bundle(spec_h0: HeadSpec, diel: dict, proto: str, proj: ProjectorSpec):
    """Build 2D complex-stacked TinyGN polar-grid projector (`G=96`, `k=12`) with `s_col_ref`."""
    mesh = build_parametric_head_mesh(spec_h0)
    fwd = ComplexCEMForward(mesh)
    g1, g2 = head_bg_admittivities(mesh, spec_h0, diel)
    z1, z2 = diel["z1"] * spec_h0.z_scale, diel["z2"] * spec_h0.z_scale
    phi1, U1, _ = fwd.solve_basis(g1, z1)
    phi2, U2, _ = fwd.solve_basis(g2, z2)
    pairs = PAIRS[proto]
    v1r = extract_voltages(U1, pairs)
    v2r = extract_voltages(U2, pairs)
    c_i = v2r / v1r
    n2 = float(np.linalg.norm(v2r))
    J1 = fwd.compute_jacobian(phi1, pairs)
    J2 = fwd.compute_jacobian(phi2, pairs)
    # Effective real-stacked fdEIT sensitivity to real conductivity perturbation (df2 - c_i * df1) / ||v2r||
    roi = mesh.tri_region == 0
    J_fd_c = (J2[:, roi] - c_i[:, None] * J1[:, roi]) / n2
    J_fd_r = mat_to_real(J_fd_c)  # (2M, N_roi)
    J_proj = proj.apply(J_fd_r.T).T  # apply P_perp to columns!

    P_grid, xy_g = build_polar_grid_projector_from_mesh(mesh, roi, r_brain=0.72, n_r=8, n_th=12)
    # Physical coordinates of polar cells [m]
    xy_phys = np.stack([xy_g[:, 0] * spec_h0.a, xy_g[:, 1] * spec_h0.b], axis=1)
    # Aggregate Jacobian columns onto 96 polar cells (sum over triangles in cell)
    # P_grid is area-avg; cell sensitivity uses sum of triangle sensitivities:
    area_roi = mesh.tri_area[roi]
    # Weight triangles uniformly into cells matching area-avg transpose scaled by total cell area
    P_sum = np.where(P_grid > 0, 1.0, 0.0)
    J_g = J_proj @ P_sum.T  # (2M, 96)
    s_col_ref = np.linalg.norm(J_g, axis=0)
    # Save both Tikhonov (p=0.0) and NOSER (p=0.50 with s_col_ref!)
    U_t, sv_t, Vt_t, sc_t, tr_t = build_weighted_tikh_svd(J_g, p=0.0)
    U_n, sv_n, Vt_n, sc_n, tr_n = build_weighted_tikh_svd(J_g, p=0.50, s_col_ref=s_col_ref, s_col_floor_frac=0.25)
    return {
        "xy_phys": xy_phys,
        "xy_norm": xy_g,
        "s_col_ref": s_col_ref,
        "tikh_svd": (U_t, sv_t, Vt_t, sc_t, tr_t),
        "noser_svd": (U_n, sv_n, Vt_n, sc_n, tr_n),
    }


def main():
    t_start = time.perf_counter()
    for sub in ("results", "plots", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Pre-flight gradient check
    grad_errs = verify_all_custom_gradients()
    assert all(v < 1e-5 for v in grad_errs.values()), grad_errs
    print(f"[Step 0] Custom FD gradients OK (max={max(grad_errs.values()):.3e})")

    diel = load_dielectric_config()
    fams = make_head_families(rng)

    # Verify strict shape_id disjointness
    tr_ids = {s.shape_id for s in fams["M_train"]}
    va_ids = {s.shape_id for s in fams["M_val"]}
    ood_ids = {s.shape_id for s in fams["test_OOD_shape"] + fams["test_OOD_thick"] + fams["test_OOD_rot"]}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(ood_ids) and va_ids.isdisjoint(ood_ids)
    assert fams["H0"][0].shape_id not in tr_ids | va_ids | ood_ids

    # 2. Sample test splits FIRST so train/val enforce strict spatial disjointness from test!
    test_specs = {
        "test_ID": (fams["test_ID"], 120, 60),
        "test_OOD_shape": (fams["test_OOD_shape"], 120, 60),
        "test_OOD_thick": (fams["test_OOD_thick"], 80, 40),
        "test_OOD_rot": (fams["test_OOD_rot"], 80, 40),
    }
    test_items: Dict[str, List[dict]] = {}
    test_xy_list = []
    for sname, (slist, n_les, n_nul) in test_specs.items():
        items = []
        # Mild background variation pools (keep unique bg configs reasonable for cache speed)
        if sname == "test_OOD_rot":
            # 40 lesions + 20 nulls for +22.5 (1el); 20+10 each for -15 and +15 (offgrid)
            rot_counts = [(slist[0], 40, 20, "test_OOD_rot_1el"), (slist[1], 20, 10, "test_OOD_rot_offgrid"), (slist[2], 20, 10, "test_OOD_rot_offgrid")]
            for sp, nl, nn, stag in rot_counts:
                sp_bg = _sample_bg_variant(sp, rng, mild=True)
                for _ in range(nl):
                    it = _sample_lesion_sample(sp_bg, stag, rng, None)
                    items.append(it)
                    test_xy_list.append((it["cx"], it["cy"]))
                for _ in range(nn):
                    items.append(_sample_null_sample(sp_bg, stag, rng))
        else:
            bg_pool = [_sample_bg_variant(slist[i % len(slist)], rng, mild=True) for i in range(max(len(slist), 4))]
            for i in range(n_les):
                sp_bg = bg_pool[i % len(bg_pool)]
                it = _sample_lesion_sample(sp_bg, sname, rng, None)
                items.append(it)
                test_xy_list.append((it["cx"], it["cy"]))
            for i in range(n_nul):
                items.append(_sample_null_sample(bg_pool[i % len(bg_pool)], sname, rng))
        test_items[sname] = items

    forbidden_xy = np.asarray(test_xy_list, dtype=np.float64)

    # Sample Regime S (H0 only, 4 mild bg variants)
    s_bgs = [_sample_bg_variant(fams["H0"][0], rng, mild=True) for _ in range(4)]
    s_tr = [_sample_lesion_sample(s_bgs[i % 4], "S_train", rng, forbidden_xy) for i in range(1200)] + [
        _sample_null_sample(s_bgs[i % 4], "S_train", rng) for i in range(400)
    ]
    s_va = [_sample_lesion_sample(s_bgs[i % 4], "S_val", rng, forbidden_xy) for i in range(300)] + [
        _sample_null_sample(s_bgs[i % 4], "S_val", rng) for i in range(100)
    ]

    # Sample Regime M (24 disjoint train shapes, 6 disjoint val shapes)
    m_tr_bgs = [_sample_bg_variant(sp, rng, mild=True) for sp in fams["M_train"]]
    m_va_bgs = [_sample_bg_variant(sp, rng, mild=True) for sp in fams["M_val"]]
    m_tr = [_sample_lesion_sample(m_tr_bgs[i % len(m_tr_bgs)], "M_train", rng, forbidden_xy) for i in range(1200)] + [
        _sample_null_sample(m_tr_bgs[i % len(m_tr_bgs)], "M_train", rng) for i in range(400)
    ]
    m_va = [_sample_lesion_sample(m_va_bgs[i % len(m_va_bgs)], "M_val", rng, forbidden_xy) for i in range(300)] + [
        _sample_null_sample(m_va_bgs[i % len(m_va_bgs)], "M_val", rng) for i in range(100)
    ]

    # Verify strict lesion spatial disjointness (min_dist >= 1.5 mm)
    tr_xy = np.array([(it["cx"], it["cy"]) for it in s_tr + s_va + m_tr + m_va if it["is_anom"] == 1])
    # Check nearest neighbor distance in chunks
    min_d = float("inf")
    for k in range(0, len(forbidden_xy), 50):
        blk = forbidden_xy[k : k + 50]
        d2 = np.sum((blk[:, None, :] - tr_xy[None, :, :]) ** 2, axis=2)
        min_d = min(min_d, float(np.sqrt(np.min(d2))))
    assert min_d >= 0.00149, f"Spatial leak! min_d={min_d}"
    print(f"[Step 1] Disjoint splits OK: min test↔train/val lesion dist = {min_d*1e3:.3f} mm")

    # Save metadata CSV (also used by plots & audit)
    all_items = s_tr + s_va + m_tr + m_va
    for items in test_items.values():
        all_items.extend(items)
    meta_csv = OUT_DIR / "results" / "expA_splits_meta.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "shape_id", "is_anom", "p_type", "y_2cls", "cx_m", "cy_m", "r_inc_mm", "rho", "sector8", "quad4", "a_m", "b_m", "t_scalp_rel", "t_skull_rel", "t_csf_rel", "rot_deg", "fine", "n_el_inc"])
        # Placeholder n_el_inc updated after solve

    # 3. Solve EXACT nonlinear 2D 4-layer CEM for ALL splits in parallel
    t_gen = time.perf_counter()
    data_raw: Dict[str, Dict[str, np.ndarray]] = {}
    split_bundles = [
        ("S_train", s_tr), ("S_val", s_va),
        ("M_train", m_tr), ("M_val", m_va),
        ("test_ID", test_items["test_ID"]),
        ("test_OOD_shape", test_items["test_OOD_shape"]),
        ("test_OOD_thick", test_items["test_OOD_thick"]),
        ("test_OOD_rot", test_items["test_OOD_rot"]),
    ]
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "shape_id", "is_anom", "p_type", "y_2cls", "cx_m", "cy_m", "r_inc_mm", "rho", "sector8", "quad4", "a_m", "b_m", "t_scalp_rel", "t_skull_rel", "t_csf_rel", "rot_deg", "fine", "n_el_inc"])
        for name, items in split_bundles:
            xo, xs, ni = solve_split_parallel(items, diel, n_workers=N_WORKERS)
            data_raw[name] = {
                "opp_unique_d8": xo,
                "skip5_d6": xs,
                "y_bin": np.array([it["is_anom"] for it in items], dtype=int),
                "y_2cls": np.array([it["y_2cls"] for it in items], dtype=int),
                "s8": np.array([it["sector8"] for it in items], dtype=int),
                "q4": np.array([it["quad4"] for it in items], dtype=int),
                "xy": np.array([(it["cx"], it["cy"]) for it in items], dtype=np.float64),
                "rho": np.array([it["rho"] for it in items], dtype=np.float64),
                "subsplit": np.array([it["split"] for it in items], dtype=object),
            }
            for it, cnt in zip(items, ni):
                sd = it["spec_dict"]
                w.writerow([
                    it["split"], it["shape_id"], it["is_anom"], it["p_type"], it["y_2cls"],
                    f"{it['cx']:.6f}", f"{it['cy']:.6f}", f"{it['r_inc_m']*1e3:.3f}", f"{it['rho']:.4f}",
                    it["sector8"], it["quad4"], f"{sd['a']:.5f}", f"{sd['b']:.5f}",
                    f"{sd['t_scalp_rel']:.4f}", f"{sd['t_skull_rel']:.4f}", f"{sd['t_csf_rel']:.4f}",
                    f"{sd['rot_deg']:.2f}", int(sd["fine"]), int(cnt),
                ])
            # Verify r_min parity
            rho_a = data_raw[name]["rho"][data_raw[name]["y_bin"] == 1]
            assert float(np.min(rho_a)) >= RHO_MIN - 1e-9
            print(f"  Solved {name:14s}: N={len(items):4d} (anom={int(np.sum(data_raw[name]['y_bin'])):4d}, "
                  f"rho=[{rho_a.min():.3f}, {rho_a.max():.3f}])")
    t_gen_s = time.perf_counter() - t_gen
    print(f"[Step 1] Exact nonlinear 2D CEM generation finished in {t_gen_s:.1f} s")

    # 4. Build P_perp projectors strictly from train shapes (H0 for controlled comparison, plus M-ens diagnostic)
    projs_h0 = {p: build_nuisance_projector_2d(fams["H0"], diel, p, rank=24) for p in PROTOCOLS}
    ens_specs = [fams["H0"][0], fams["M_train"][0], fams["M_train"][12]]
    projs_ens = {p: build_nuisance_projector_2d(ens_specs, diel, p, rank=24) for p in PROTOCOLS}

    # Log null residual suppression diagnostics (H0 P_perp vs Ens P_perp)
    pperp_diag = {}
    for p in PROTOCOLS:
        pperp_diag[p] = {}
        for sname in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
            nul_m = data_raw[sname]["y_bin"] == 0
            Xn = data_raw[sname][p][nul_m]
            raw_rms = float(np.sqrt(np.mean(np.sum(Xn ** 2, axis=1))))
            h0_rms = float(np.sqrt(np.mean(np.sum(projs_h0[p].apply(Xn) ** 2, axis=1))))
            ens_rms = float(np.sqrt(np.mean(np.sum(projs_ens[p].apply(Xn) ** 2, axis=1))))
            pperp_diag[p][sname] = {
                "raw_rms_pct": raw_rms * 100.0,
                "h0_pperp_rms_pct": h0_rms * 100.0,
                "ens_pperp_rms_pct": ens_rms * 100.0,
                "h0_supp_x": raw_rms / max(h0_rms, 1e-18),
                "ens_supp_x": raw_rms / max(ens_rms, 1e-18),
            }
            print(f"  Null P_perp [{p:13s}] {sname:14s}: raw={raw_rms*100:.4f}% -> H0={h0_rms*100:.4f}% ({raw_rms/h0_rms:.1f}x) | Ens={ens_rms*100:.4f}% ({raw_rms/ens_rms:.1f}x)")

    # 5. Build TinyGN bundles (H0 coarse mesh, with s_col_ref)
    tgn_bundles = {p: build_tinygn_2d_bundle(fams["H0"][0], diel, p, projs_h0[p]) for p in PROTOCOLS}

    # 6. Training & Evaluation Loop
    # Controlled P_perp = projs_h0[proto] for BOTH Regime S & Regime M to isolate training-regime shape bias!
    all_rows = []
    budget_rows = []
    curve_rows = []
    drift_rows = []
    eval_splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot", "test_OOD_rot_1el", "test_OOD_rot_offgrid"]

    def _get_split_slice(sname: str, proto: str):
        if sname in ("test_OOD_rot_1el", "test_OOD_rot_offgrid"):
            d0 = data_raw["test_OOD_rot"]
            m = d0["subsplit"] == sname
            return {k: (v[m] if isinstance(v, np.ndarray) else v) for k, v in d0.items() if k != "skip5_d6" and k != "opp_unique_d8"} | {"X": d0[proto][m]}
        d0 = data_raw[sname]
        return {k: v for k, v in d0.items() if k != "skip5_d6" and k != "opp_unique_d8"} | {"X": d0[proto]}

    # Pre-project clean data with H0 P_perp
    Xp_clean: Dict[Tuple[str, str], np.ndarray] = {}
    for p in PROTOCOLS:
        for sname in ("S_train", "S_val", "M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
            Xp_clean[(sname, p)] = projs_h0[p].apply(data_raw[sname][p])

    r_ref_mean = float(0.72 * 0.5 * (H0_BASE["a"] + H0_BASE["b"]))  # ~0.06336 m

    # Model configs strictly <= 24 KiB ESTIMATED_INT8_BYTES
    mlp_cfgs = {
        "opp_unique_d8": {"bin": (32, 16), "s8": (32, 16), "2cls": (16,), "xy": (24, 16)},
        "skip5_d6":      {"bin": (24, 16), "s8": (24, 16), "2cls": (8,),  "xy": (16, 12)},
    }

    t_train = time.perf_counter()
    for proto in PROTOCOLS:
        M_real = 192 if proto == "opp_unique_d8" else 384
        # Print footprints once
        mb = TinyMLP(M_real, mlp_cfgs[proto]["bin"], "binary").footprint()
        ms = TinyMLP(M_real, mlp_cfgs[proto]["s8"], "sector8").footprint()
        mc = TinyMLP(M_real, mlp_cfgs[proto]["2cls"], "2class").footprint()
        mx = TinyMLP(M_real, mlp_cfgs[proto]["xy"], "xy").footprint()
        cb = EquivCircCNN(24, "binary", H1=8, H2=8, Hh=8).footprint()
        cs = EquivCircCNN(24, "sector8", H1=8, H2=8, Hh=8).footprint()
        cc = EquivCircCNN(24, "2class", H1=8, H2=8, Hh=8).footprint()
        cx = EquivCircCNN(24, "xy", H1=8, H2=8, Hh=8).footprint()
        tgn_bytes = 12 * (96 + M_real) + 8 * 12 + 8 * 96 + 4
        tgn_macs = 12 * (96 + M_real)
        budget_rows.extend([
            {"protocol": proto, "model": "MLP_bin+s8+2cls", "bin_B": mb["est_int8_bytes"], "s8_B": ms["est_int8_bytes"], "cls2_B": mc["est_int8_bytes"], "xy_B": mx["est_int8_bytes"], "combined_B": mb["est_int8_bytes"]+ms["est_int8_bytes"]+mc["est_int8_bytes"], "combined_macs": mb["macs"]+ms["macs"]+mc["macs"], "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": proto, "model": "CircCNN_bin+s8+2cls", "bin_B": cb["est_int8_bytes"], "s8_B": cs["est_int8_bytes"], "cls2_B": cc["est_int8_bytes"], "xy_B": cx["est_int8_bytes"], "combined_B": cb["est_int8_bytes"]+cs["est_int8_bytes"]+cc["est_int8_bytes"], "combined_macs": cb["macs"]+cs["macs"], "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": proto, "model": "TinyGN_grid96_k12", "bin_B": 0, "s8_B": 0, "cls2_B": 0, "xy_B": tgn_bytes, "combined_B": tgn_bytes, "combined_macs": tgn_macs, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
        ])

        for snr_db in SNRS_DB:
            # Generate deterministic val & train noise + N_MC_TEST test draws
            nrng = np.random.default_rng(SEED + int(snr_db) * 100 + (0 if proto == "opp_unique_d8" else 17))
            X_te_mc = {}
            X_te_drift_raw = {}
            X_te_drift_r1 = {}
            for sname in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                base = Xp_clean[(sname, proto)]
                draws = [add_white_noise(base, snr_db, nrng) for _ in range(N_MC_TEST)]
                X_te_mc[sname] = draws
                if sname == "test_OOD_shape" and snr_db in (68.0, 75.0):
                    dr_raw = [add_smooth_dipole_drift(dr, snr_db, 2.0, nrng, proto) for dr in draws]
                    # Apply blind rank1_detrend per draw batch (no labels used!)
                    dr_r1 = [rank1_detrend(d_i)[0] for d_i in dr_raw]
                    X_te_drift_raw[sname] = dr_raw
                    X_te_drift_r1[sname] = dr_r1

            for regime in ("S", "M"):
                tr_key = f"{regime}_train"
                va_key = f"{regime}_val"
                rrng = np.random.default_rng(SEED + int(snr_db) * 1000 + (1 if regime == "S" else 2))
                Xtr = add_white_noise(Xp_clean[(tr_key, proto)], snr_db, rrng)
                Xva = add_white_noise(Xp_clean[(va_key, proto)], snr_db, rrng)
                yb_tr, yb_va = data_raw[tr_key]["y_bin"], data_raw[va_key]["y_bin"]
                ma_tr, ma_va = yb_tr == 1, yb_va == 1
                s8_tr, s8_va = data_raw[tr_key]["s8"][ma_tr], data_raw[va_key]["s8"][ma_va]
                q4_tr, q4_va = data_raw[tr_key]["q4"][ma_tr], data_raw[va_key]["q4"][ma_va]
                c2_tr, c2_va = data_raw[tr_key]["y_2cls"][ma_tr], data_raw[va_key]["y_2cls"][ma_va]
                xy_tr, xy_va = data_raw[tr_key]["xy"][ma_tr], data_raw[va_key]["xy"][ma_va]
                xy_tr_n, xy_va_n = xy_tr / r_ref_mean, xy_va / r_ref_mean

                # --- Model 1: LogReg_Ridge (+ Norm energy binary anchor) ---
                th_norm = float(np.quantile(np.linalg.norm(Xva[yb_va == 0], axis=1), 0.95))
                sc_s8 = StandardScaler().fit(Xtr[ma_tr])
                Xtr_a_sc, Xva_a_sc = sc_s8.transform(Xtr[ma_tr]), sc_s8.transform(Xva[ma_va])
                best_c, best_acc = 1.0, -1.0
                for C in (0.01, 0.1, 1.0, 10.0):
                    clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED).fit(Xtr_a_sc, s8_tr)
                    acc = float(np.mean(clf.predict(Xva_a_sc) == s8_va))
                    if acc > best_acc:
                        best_acc, best_c = acc, C
                lr_s8 = LogisticRegression(C=best_c, max_iter=1500, random_state=SEED).fit(Xtr_a_sc, s8_tr)
                lr_2c = LogisticRegression(C=best_c, max_iter=1500, random_state=SEED).fit(Xtr_a_sc, c2_tr)
                best_a, best_pe = 10.0, float("inf")
                for alpha in (1.0, 10.0, 100.0, 1000.0):
                    rg = Ridge(alpha=alpha).fit(Xtr_a_sc, xy_tr_n)
                    pe = float(np.median(np.linalg.norm(rg.predict(Xva_a_sc) - xy_va_n, axis=1)))
                    if pe < best_pe:
                        best_pe, best_a = pe, alpha
                ridge_xy = Ridge(alpha=best_a).fit(Xtr_a_sc, xy_tr_n)

                # Record train & val for LogReg_Ridge
                def _eval_lr(X_in, yb_in, s8_in, q4_in, c2_in, xy_in):
                    sc_b = np.linalg.norm(X_in, axis=1)
                    bm = eval_binary_at_val_th(sc_b, yb_in, th_norm)
                    ma = yb_in == 1
                    Xa = sc_s8.transform(X_in[ma])
                    pr8 = lr_s8.predict_proba(Xa)
                    sm = compute_s8_class_metrics(pr8, xy_in[ma], s8_in[ma], q4_in[ma])
                    pxy = ridge_xy.predict(Xa) * r_ref_mean
                    lm = compute_loc_metrics(pxy, xy_in[ma], s8_in[ma], q4_in[ma], r_ref=r_ref_mean)
                    b2 = float(balanced_accuracy_score(c2_in[ma], lr_2c.predict(Xa)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                for sp_lbl, Xin, ybin, s8in, q4in, c2in, xyin in [
                    ("train", Xtr, yb_tr, data_raw[tr_key]["s8"], data_raw[tr_key]["q4"], data_raw[tr_key]["y_2cls"], data_raw[tr_key]["xy"]),
                    ("val", Xva, yb_va, data_raw[va_key]["s8"], data_raw[va_key]["q4"], data_raw[va_key]["y_2cls"], data_raw[va_key]["xy"]),
                ]:
                    m = _eval_lr(Xin, ybin, s8in, q4in, c2in, xyin)
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "LogReg_Ridge", "quant": "fp32", "split": sp_lbl, "n_mc": 1, "note": f"C={best_c},alpha={best_a}", **m})

                for sname in eval_splits:
                    src_name = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d0 = data_raw[src_name]
                    mk = (d0["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d0["y_bin"]), dtype=bool)
                    mets = [_eval_lr(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["y_2cls"][mk], d0["xy"][mk]) for dr in X_te_mc[src_name]]
                    avg = {k: float(np.nanmean([mm[k] for mm in mets])) for k in mets[0]}
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "LogReg_Ridge", "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, "note": f"C={best_c},alpha={best_a}", **avg})

                # --- Model 2: TinyGN_grid96_k12 (damped lam_rel=10.0 + L-curve ref, s_col_ref aware!) ---
                tgn = tgn_bundles[proto]
                U_t, sv_t, Vt_t, sc_t, tr_t = tgn["tikh_svd"]
                lam_grid = np.logspace(-2, 2.5, 20)
                _, lam_lc = gcv_and_lcurve(U_t, sv_t, tr_t, Xva[ma_va], lam_grid)
                for tgn_label, lam_use in [("TinyGN_damped10", 10.0), ("TinyGN_lcurve", max(lam_lc, 0.05))]:
                    R_full = projector_from_svd(U_t, sv_t, Vt_t, sc_t, tr_t, lam_rel=lam_use)
                    Uf, Vf = compress_projector_svd(R_full, rank=12)
                    R_k12 = Uf @ Vf
                    # Binary anomaly score: linear image L2 norm ||R_k12 @ x||_2
                    va_imgs = R_k12 @ Xva.T
                    th_tgn = float(np.quantile(np.linalg.norm(va_imgs[:, yb_va == 0], axis=0), 0.95))

                    def _eval_tgn(X_in, yb_in, s8_in, q4_in, xy_in, quant="fp32"):
                        ma = yb_in == 1
                        if quant == "fp32":
                            imgs = R_k12 @ X_in.T
                            sc_b = np.linalg.norm(imgs, axis=0)
                            bm = eval_binary_at_val_th(sc_b, yb_in, th_tgn)
                            pxy = centroid_from_ds(np.abs(imgs[:, ma]), tgn["xy_phys"], thresh_frac=0.5, power=2.0)
                        else:
                            # int8_sim centroid
                            pxy, _, _ = eval_svd_int8_sim(Uf, Vf, X_in[ma], tgn["xy_phys"], th=0.5, power=2.0)
                            # linear score in int8_sim approx from R_k12
                            bm = {"auroc": float("nan"), "recall_at_th": float("nan"), "actual_spec": float("nan")}
                        lm = compute_loc_metrics(pxy, xy_in[ma], s8_in[ma], q4_in[ma], r_ref=r_ref_mean)
                        return {**bm, **lm, "bal2": float("nan")}

                    for sp_lbl, Xin, ybin, s8in, q4in, xyin in [
                        ("train", Xtr, yb_tr, data_raw[tr_key]["s8"], data_raw[tr_key]["q4"], data_raw[tr_key]["xy"]),
                        ("val", Xva, yb_va, data_raw[va_key]["s8"], data_raw[va_key]["q4"], data_raw[va_key]["xy"]),
                    ]:
                        m = _eval_tgn(Xin, ybin, s8in, q4in, xyin, "fp32")
                        all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": tgn_label, "quant": "fp32", "split": sp_lbl, "n_mc": 1, "note": f"lam_rel={lam_use:.3f}", **m})

                    for sname in eval_splits:
                        src_name = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                        d0 = data_raw[src_name]
                        mk = (d0["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d0["y_bin"]), dtype=bool)
                        mets_f = [_eval_tgn(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["xy"][mk], "fp32") for dr in X_te_mc[src_name]]
                        avg_f = {k: float(np.nanmean([mm[k] for mm in mets_f])) for k in mets_f[0]}
                        all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": tgn_label, "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, "note": f"lam_rel={lam_use:.3f}", **avg_f})
                        if sname in ("test_ID", "test_OOD_shape") and tgn_label == "TinyGN_damped10":
                            mets_q = [_eval_tgn(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["xy"][mk], "int8_sim") for dr in X_te_mc[src_name][:5]]
                            avg_q = {k: float(np.nanmean([mm[k] for mm in mets_q])) for k in mets_q[0]}
                            all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": tgn_label, "quant": "int8_sim", "split": sname, "n_mc": 5, "note": f"lam_rel={lam_use:.3f}", **avg_q})

                # --- Model 3: TinyMLP (dense, <= 24 KiB) ---
                cfg = mlp_cfgs[proto]
                mlp_b = TinyMLP(M_real, cfg["bin"], "binary", seed=SEED)
                hb = mlp_b.fit(Xtr, yb_tr, Xva, yb_va, epochs=60, batch_size=64, lr=3e-3, weight_decay=2e-3, seed=SEED)
                mlp_s = TinyMLP(M_real, cfg["s8"], "sector8", seed=SEED + 1)
                hs = mlp_s.fit(Xtr[ma_tr], s8_tr, Xva[ma_va], s8_va, epochs=60, batch_size=64, lr=3e-3, weight_decay=2e-3, seed=SEED + 1)
                mlp_c = TinyMLP(M_real, cfg["2cls"], "2class", seed=SEED + 2)
                hc = mlp_c.fit(Xtr[ma_tr], c2_tr, Xva[ma_va], c2_va, epochs=60, batch_size=64, lr=3e-3, weight_decay=2e-3, seed=SEED + 2)
                mlp_x = TinyMLP(M_real, cfg["xy"], "xy", seed=SEED + 3)
                hx = mlp_x.fit(Xtr[ma_tr], xy_tr_n, Xva[ma_va], xy_va_n, epochs=60, batch_size=64, lr=3e-3, weight_decay=2e-3, seed=SEED + 3)

                for t_lbl, hlist in [("binary", hb), ("sector8", hs), ("2class", hc), ("xy", hx)]:
                    if snr_db == 68.0:
                        for row in hlist:
                            curve_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "MLP", "task": t_lbl, **row})

                th_mlp = float(np.quantile(mlp_b.predict(Xva[yb_va == 0]), 0.95))
                qm_b, qm_s, qm_c, qm_x = mlp_b.quantize_int8(), mlp_s.quantize_int8(), mlp_c.quantize_int8(), mlp_x.quantize_int8()

                def _eval_mlp(X_in, yb_in, s8_in, q4_in, c2_in, xy_in, quant="fp32"):
                    ma = yb_in == 1
                    if quant == "fp32":
                        pb = mlp_b.predict(X_in)
                        ps = mlp_s.predict(X_in[ma])
                        pc = mlp_c.predict(X_in[ma])
                        px = mlp_x.predict(X_in[ma]) * r_ref_mean
                    else:
                        pb = mlp_b.predict_int8_sim(X_in, qm_b)
                        ps = mlp_s.predict_int8_sim(X_in[ma], qm_s)
                        pc = mlp_c.predict_int8_sim(X_in[ma], qm_c)
                        px = mlp_x.predict_int8_sim(X_in[ma], qm_x) * r_ref_mean
                    bm = eval_binary_at_val_th(pb, yb_in, th_mlp)
                    sm = compute_s8_class_metrics(ps, xy_in[ma], s8_in[ma], q4_in[ma])
                    lm = compute_loc_metrics(px, xy_in[ma], s8_in[ma], q4_in[ma], r_ref=r_ref_mean)
                    b2 = float(balanced_accuracy_score(c2_in[ma], (pc >= 0.5).astype(int)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                for sp_lbl, Xin, ybin, s8in, q4in, c2in, xyin in [
                    ("train", Xtr, yb_tr, data_raw[tr_key]["s8"], data_raw[tr_key]["q4"], data_raw[tr_key]["y_2cls"], data_raw[tr_key]["xy"]),
                    ("val", Xva, yb_va, data_raw[va_key]["s8"], data_raw[va_key]["q4"], data_raw[va_key]["y_2cls"], data_raw[va_key]["xy"]),
                ]:
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "MLP", "quant": "fp32", "split": sp_lbl, "n_mc": 1, "note": f"th_val={th_mlp:.4f}", **_eval_mlp(Xin, ybin, s8in, q4in, c2in, xyin)})

                for sname in eval_splits:
                    src_name = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d0 = data_raw[src_name]
                    mk = (d0["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d0["y_bin"]), dtype=bool)
                    mets = [_eval_mlp(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["y_2cls"][mk], d0["xy"][mk], "fp32") for dr in X_te_mc[src_name]]
                    avg = {k: float(np.nanmean([mm[k] for mm in mets])) for k in mets[0]}
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "MLP", "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, "note": f"th_val={th_mlp:.4f}", **avg})
                    if sname in ("test_ID", "test_OOD_shape"):
                        mets_q = [_eval_mlp(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["y_2cls"][mk], d0["xy"][mk], "int8_sim") for dr in X_te_mc[src_name][:5]]
                        avg_q = {k: float(np.nanmean([mm[k] for mm in mets_q])) for k in mets_q[0]}
                        all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "MLP", "quant": "int8_sim", "split": sname, "n_mc": 5, "note": f"th_val={th_mlp:.4f}", **avg_q})

                # --- Model 4: EquivCircCNN (exact 1-el / 2-el cyclic shift equivariant!) ---
                Rtr = make_ring_tensor(Xtr, proto)
                Rva = make_ring_tensor(Xva, proto)
                cnn_b = EquivCircCNN(24, "binary", H1=8, H2=8, Hh=8, k=3, seed=SEED)
                hcb = cnn_b.fit(Rtr, yb_tr, Rva, yb_va, epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED)
                cnn_s = EquivCircCNN(24, "sector8", H1=8, H2=8, Hh=8, k=3, seed=SEED + 1)
                hcs = cnn_s.fit(Rtr[ma_tr], s8_tr, Rva[ma_va], s8_va, epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 1)
                cnn_c = EquivCircCNN(24, "2class", H1=8, H2=8, Hh=8, k=3, seed=SEED + 2)
                hcc = cnn_c.fit(Rtr[ma_tr], c2_tr, Rva[ma_va], c2_va, epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 2)
                cnn_x = EquivCircCNN(24, "xy", H1=8, H2=8, Hh=8, k=3, seed=SEED + 3)
                hcx = cnn_x.fit(Rtr[ma_tr], xy_tr_n, Rva[ma_va], xy_va_n, epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 3)

                for t_lbl, hlist in [("binary", hcb), ("sector8", hcs), ("2class", hcc), ("xy", hcx)]:
                    if snr_db == 68.0:
                        for row in hlist:
                            curve_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "CircCNN_tiny", "task": t_lbl, **row})

                th_cnn = float(np.quantile(cnn_b.predict(Rva[yb_va == 0]), 0.95))
                qc_b, qc_s, qc_c, qc_x = cnn_b.quantize_int8(), cnn_s.quantize_int8(), cnn_c.quantize_int8(), cnn_x.quantize_int8()

                def _eval_cnn(X_in, yb_in, s8_in, q4_in, c2_in, xy_in, quant="fp32"):
                    Rin = make_ring_tensor(X_in, proto)
                    ma = yb_in == 1
                    if quant == "fp32":
                        pb = cnn_b.predict(Rin)
                        ps = cnn_s.predict(Rin[ma])
                        pc = cnn_c.predict(Rin[ma])
                        px = cnn_x.predict(Rin[ma]) * r_ref_mean
                    else:
                        pb = cnn_b.predict_int8_sim(Rin, qc_b)
                        ps = cnn_s.predict_int8_sim(Rin[ma], qc_s)
                        pc = cnn_c.predict_int8_sim(Rin[ma], qc_c)
                        px = cnn_x.predict_int8_sim(Rin[ma], qc_x) * r_ref_mean
                    bm = eval_binary_at_val_th(pb, yb_in, th_cnn)
                    sm = compute_s8_class_metrics(ps, xy_in[ma], s8_in[ma], q4_in[ma])
                    lm = compute_loc_metrics(px, xy_in[ma], s8_in[ma], q4_in[ma], r_ref=r_ref_mean)
                    b2 = float(balanced_accuracy_score(c2_in[ma], (pc >= 0.5).astype(int)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                for sp_lbl, Xin, ybin, s8in, q4in, c2in, xyin in [
                    ("train", Xtr, yb_tr, data_raw[tr_key]["s8"], data_raw[tr_key]["q4"], data_raw[tr_key]["y_2cls"], data_raw[tr_key]["xy"]),
                    ("val", Xva, yb_va, data_raw[va_key]["s8"], data_raw[va_key]["q4"], data_raw[va_key]["y_2cls"], data_raw[va_key]["xy"]),
                ]:
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "CircCNN_tiny", "quant": "fp32", "split": sp_lbl, "n_mc": 1, "note": f"th_val={th_cnn:.4f}", **_eval_cnn(Xin, ybin, s8in, q4in, c2in, xyin)})

                for sname in eval_splits:
                    src_name = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d0 = data_raw[src_name]
                    mk = (d0["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d0["y_bin"]), dtype=bool)
                    mets = [_eval_cnn(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["y_2cls"][mk], d0["xy"][mk], "fp32") for dr in X_te_mc[src_name]]
                    avg = {k: float(np.nanmean([mm[k] for mm in mets])) for k in mets[0]}
                    all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "CircCNN_tiny", "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, "note": f"th_val={th_cnn:.4f}", **avg})
                    if sname in ("test_ID", "test_OOD_shape"):
                        mets_q = [_eval_cnn(dr[mk], d0["y_bin"][mk], d0["s8"][mk], d0["q4"][mk], d0["y_2cls"][mk], d0["xy"][mk], "int8_sim") for dr in X_te_mc[src_name][:5]]
                        avg_q = {k: float(np.nanmean([mm[k] for mm in mets_q])) for k in mets_q[0]}
                        all_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": "CircCNN_tiny", "quant": "int8_sim", "split": sname, "n_mc": 5, "note": f"th_val={th_cnn:.4f}", **avg_q})

                # --- Exp C: Additive smooth_dipole_drift (alpha=2.0x sigma_white) on test_OOD_shape ---
                if snr_db in (68.0, 75.0):
                    d0 = data_raw["test_OOD_shape"]
                    U_t, sv_t, Vt_t, sc_t, tr_t = tgn["tikh_svd"]
                    R_d10 = projector_from_svd(U_t, sv_t, Vt_t, sc_t, tr_t, lam_rel=10.0)
                    Uf_d10, Vf_d10 = compress_projector_svd(R_d10, rank=12)
                    R_k12_d10 = Uf_d10 @ Vf_d10
                    th_tgn_d10 = float(np.quantile(np.linalg.norm((R_k12_d10 @ Xva.T)[:, yb_va == 0], axis=0), 0.95))

                    for cond, draws_c in [("drift_raw", X_te_drift_raw["test_OOD_shape"]), ("drift_rank1", X_te_drift_r1["test_OOD_shape"])]:
                        for m_lbl, fn in [
                            ("LogReg_Ridge", lambda x: _eval_lr(x, d0["y_bin"], d0["s8"], d0["q4"], d0["y_2cls"], d0["xy"])),
                            ("TinyGN_damped10", lambda x: {**eval_binary_at_val_th(np.linalg.norm(R_k12_d10 @ x.T, axis=0), d0["y_bin"], th_tgn_d10), **compute_loc_metrics(centroid_from_ds(np.abs((R_k12_d10 @ x.T)[:, d0["y_bin"]==1]), tgn["xy_phys"], 0.5, 2.0), d0["xy"][d0["y_bin"]==1], d0["s8"][d0["y_bin"]==1], d0["q4"][d0["y_bin"]==1], r_ref_mean)}),
                            ("MLP", lambda x: _eval_mlp(x, d0["y_bin"], d0["s8"], d0["q4"], d0["y_2cls"], d0["xy"], "fp32")),
                            ("CircCNN_tiny", lambda x: _eval_cnn(x, d0["y_bin"], d0["s8"], d0["q4"], d0["y_2cls"], d0["xy"], "fp32")),
                        ]:
                            ms_c = [fn(dc) for dc in draws_c]
                            avg_c = {k: float(np.nanmean([mm[k] for mm in ms_c])) for k in ms_c[0]}
                            drift_rows.append({"protocol": proto, "snr_db": snr_db, "regime": regime, "model": m_lbl, "condition": cond, "alpha_x": 2.0, "n_mc": N_MC_TEST, **avg_c})

                print(f"  Done proto={proto:13s} snr={snr_db:4.0f}dB regime={regime} (elapsed={time.perf_counter()-t_train:.1f}s)")

    # Save CSVs
    def _write_csv(path: Path, rows: List[dict]):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    _write_csv(OUT_DIR / "results" / "expB_all_splits_metrics.csv", all_rows)
    _write_csv(OUT_DIR / "results" / "expB_tinyml_budget_and_quant.csv", budget_rows)
    _write_csv(OUT_DIR / "results" / "expB_learning_curves.csv", curve_rows)
    _write_csv(OUT_DIR / "results" / "expC_drift_check.csv", drift_rows)

    # Save single summary JSON
    summary = {
        "scope_labels": [
            "2D_4LAYER_CEM_HZ_1M",
            "SYNTHETIC_MULTI_ANATOMY_PROXIES",
            "ESTIMATED_INT8_BYTES",
            "SIMULATED_INT8_EVAL",
            "DESKTOP_CPU_TIMING_ONLY",
            "PARAMETRIC_PATHOLOGY_BRACKET",
            "NEEDS_MANUAL_CITATION_CHECK",
            "PARAMETRIC_PLACEHOLDER_CLOTTED_EPS_R_5000",
        ],
        "seed": SEED,
        "wall_time_data_gen_s": round(t_gen_s, 2),
        "wall_time_train_eval_s": round(time.perf_counter() - t_train, 2),
        "wall_time_total_s": round(time.perf_counter() - t_start, 2),
        "fd_grad_checks": grad_errs,
        "min_test_to_train_lesion_dist_mm": round(min_d * 1e3, 3),
        "r_min_norm_brain": RHO_MIN,
        "r_max_norm_brain": RHO_MAX,
        "n_mc_test": N_MC_TEST,
        "snrs_db": list(SNRS_DB),
        "protocols": list(PROTOCOLS),
        "chance_baselines": {"binary_auroc": 0.5, "2class_bal_acc": 0.5, "sector8": 0.125, "quad4": 0.25},
        "shape_counts": {k: len(v) for k, v in fams.items()},
        "split_counts": {name: {"total": len(items), "anom": int(sum(it["is_anom"] for it in items)), "null": int(sum(1 - it["is_anom"] for it in items))} for name, items in split_bundles},
        "pperp_null_diagnostics": pperp_diag,
        "head_specs": {k: [sp.to_dict() for sp in v] for k, v in fams.items()},
    }
    (OUT_DIR / "results" / "stage3d_multi_anatomy_bias_audit_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Total wall time: {summary['wall_time_total_s']:.1f} s ({summary['wall_time_total_s']/60:.2f} min)")


if __name__ == "__main__":
    main()
