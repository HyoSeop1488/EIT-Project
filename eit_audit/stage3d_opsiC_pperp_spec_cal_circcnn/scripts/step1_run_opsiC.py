"""Opsi C: Cross-Thickness P_perp, OOD_thick Spec Calibration, CircCNN_shared & cal_frames rank1_detrend.

PHYSICAL SCOPE (exact labels):
  - 2D_4LAYER_CEM_HZ_1M (NOT 3D)
  - SYNTHETIC_MULTI_ANATOMY_PROXIES
  - hem_clot: sigma=0.07942 S/m (Yang 2016/2017); eps_r=5000.0 PARAMETRIC_PLACEHOLDER
  - gbm, edema: PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK
  - ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL, DESKTOP_CPU_TIMING_ONLY

Read-only reuse of src/ and Opsi B anatomy_common.py. Zero writes outside OUT_DIR.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from opsiC_common import (
    EquivCircCNN,
    HeadSpec,
    SharedEquivCircCNN,
    brain_radius_m,
    build_parametric_head_mesh,
    conformal_quantile,
    extract_baseline_proxies,
    head_bg_admittivities,
    load_dielectric_config,
    make_ring_tensor,
    verify_shared_circcnn,
)
from src.cem_2d import ComplexCEMForward, add_complex_inclusion, angle_to_sector8, extract_voltages
from src.protocols import build_protocol_pairs
from src.robust_pperp import ProjectorSpec, mat_to_real, rank1_detrend, to_real, tune_soft_lambda
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    build_polar_grid_projector_from_mesh,
    build_weighted_tikh_svd,
    centroid_from_ds,
    compress_projector_svd,
    eval_svd_int8_sim,
    projector_from_svd,
)

SEED = 42
PROTOCOLS = ("opp_unique_d8", "skip5_d6")
SNRS_DB = (60.0, 68.0, 75.0)
RHO_MIN = 0.15
RHO_MAX = 0.72
R_INC_MM_LO = 10.0
R_INC_MM_HI = 15.5
N_MC_TEST = 20
N_WORKERS = 6

H0_BASE = dict(
    a=0.095, b=0.081,
    c2=0.030, s2=-0.020, c3=0.025, s3=0.015,
    t_scalp_rel=0.150, t_skull_rel=0.090, t_csf_rel=0.040,
    sk2=0.120, ss2=-0.080, rot_deg=0.0,
)
R_REF_MEAN = float(0.72 * 0.5 * (H0_BASE["a"] + H0_BASE["b"]))  # ~0.06336 m
PAIRS = {p: build_protocol_pairs(p, 16, rel_order=True) for p in PROTOCOLS}


def make_head_families(rng: np.random.Generator) -> Dict[str, List[HeadSpec]]:
    """Construct strictly disjoint head shape families (expanded M_val=12)."""
    h0_s = HeadSpec("H0", "S_ref", **H0_BASE, fine=False)
    h0_id = HeadSpec("H0_fine", "test_ID", **H0_BASE, fine=True)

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

    # Expanded M_val = 12 disjoint variable-thickness shapes!
    m_va = []
    for i in range(12):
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
            t_scalp_rel=0.150, t_skull_rel=0.090, t_csf_rel=0.040,
            sk2=float(sgn * rng.uniform(0.26, 0.34)),
            ss2=float(-sgn * rng.uniform(0.24, 0.32)),
            rot_deg=float(rng.choice([-12.0, 12.0, -8.0, 8.0])),
            fine=True,
        ))

    thick_defs = [
        (0.058, 0.040, 0.022),
        (0.068, 0.046, 0.024),
        (0.074, 0.052, 0.025),
        (0.195, 0.135, 0.058),
        (0.212, 0.150, 0.065),
        (0.228, 0.162, 0.070),
    ]
    ood_th = [
        HeadSpec(
            f"OOD_th_{i:02d}", "test_OOD_thick",
            a=H0_BASE["a"], b=H0_BASE["b"],
            c2=H0_BASE["c2"], s2=H0_BASE["s2"],
            c3=H0_BASE["c3"], s3=H0_BASE["s3"],
            t_scalp_rel=tsc, t_skull_rel=tsk, t_csf_rel=tcs,
            sk2=H0_BASE["sk2"], ss2=H0_BASE["ss2"], rot_deg=0.0,
            fine=True,
        )
        for i, (tsc, tsk, tcs) in enumerate(thick_defs)
    ]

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


def _sample_bg_variant(spec: HeadSpec, rng: np.random.Generator) -> HeadSpec:
    return HeadSpec(**{
        **spec.to_dict(),
        "wm_scale": float(rng.uniform(0.94, 1.06)),
        "skull_scale": float(rng.uniform(0.90, 1.10)),
        "scalp_scale": float(rng.uniform(0.94, 1.06)),
        "csf_scale": float(rng.uniform(0.95, 1.05)),
        "z_scale": float(rng.uniform(0.92, 1.08)),
    })


def _sample_lesion_sample(spec: HeadSpec, split_tag: str, rng: np.random.Generator, forbidden_xy: Optional[np.ndarray], min_sep_m: float = 0.0015):
    for _ in range(250):
        th = float(rng.uniform(0.0, 2.0 * np.pi))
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
            "cx": cx,
            "cy": cy,
            "r_inc_m": r_inc_m,
            "rho": rho,
            "sector8": angle_to_sector8(cx, cy),
            "quad4": int(np.floor(np.mod(np.degrees(th), 360.0) / 90.0)) % 4,
            "sig_mult": float(rng.uniform(0.90, 1.10)),
            "er_mult": float(rng.uniform(0.90, 1.10)),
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
        "sector8": -1,
        "quad4": -1,
        "sig_mult": 1.0,
        "er_mult": 1.0,
        "spec_dict": spec.to_dict(),
        "jitter_deg": rng.normal(0.0, 0.25, size=16).tolist(),
        "z_jit_rel": rng.normal(0.0, 0.05, size=16).tolist(),
    }


def _solve_chunk(args: Tuple[List[dict], dict]):
    items, diel = args
    mesh_cache: Dict[tuple, tuple] = {}
    out_opp = np.empty((len(items), 192), dtype=np.float64)
    out_s5 = np.empty((len(items), 384), dtype=np.float64)
    bp_opp = np.empty((len(items), 6), dtype=np.float64)
    bp_s5 = np.empty((len(items), 6), dtype=np.float64)
    n_el_inc = np.zeros(len(items), dtype=np.int32)

    for idx, it in enumerate(items):
        spec = HeadSpec(**it["spec_dict"])
        key = (spec.shape_id, spec.wm_scale, spec.skull_scale, spec.scalp_scale, spec.csf_scale, spec.z_scale, spec.fine)
        if key not in mesh_cache:
            mesh = build_parametric_head_mesh(spec)
            fwd = ComplexCEMForward(mesh)
            g1, g2 = head_bg_admittivities(mesh, spec, diel)
            z1, z2 = diel["z1"] * spec.z_scale, diel["z2"] * spec.z_scale
            _, U1r, _ = fwd.solve_basis(g1, z1)
            _, U2r, _ = fwd.solve_basis(g2, z2)
            v1o, v2o = extract_voltages(U1r, PAIRS["opp_unique_d8"]), extract_voltages(U2r, PAIRS["opp_unique_d8"])
            v1s, v2s = extract_voltages(U1r, PAIRS["skip5_d6"]), extract_voltages(U2r, PAIRS["skip5_d6"])
            mesh_cache[key] = (
                mesh, fwd, g1, g2, z1, z2,
                v2o / v1o, float(np.linalg.norm(v2o)), extract_baseline_proxies(v1o, v2o),
                v2s / v1s, float(np.linalg.norm(v2s)), extract_baseline_proxies(v1s, v2s),
            )
        mesh, fwd, g1, g2, z1, z2, co, no, bo, cs, ns, bs = mesh_cache[key]
        bp_opp[idx] = bo
        bp_s5[idx] = bs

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

        out_opp[idx] = to_real((extract_voltages(U2p, PAIRS["opp_unique_d8"]) - co * extract_voltages(U1p, PAIRS["opp_unique_d8"])) / no)
        out_s5[idx] = to_real((extract_voltages(U2p, PAIRS["skip5_d6"]) - cs * extract_voltages(U1p, PAIRS["skip5_d6"])) / ns)

    return out_opp, out_s5, bp_opp, bp_s5, n_el_inc


def solve_split_parallel(items: List[dict], diel: dict, n_workers: int = N_WORKERS):
    chunks = [items[i::n_workers] for i in range(n_workers)]
    idxs = [list(range(i, len(items), n_workers)) for i in range(n_workers)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_solve_chunk, [(c, diel) for c in chunks]))
    n = len(items)
    Xo = np.empty((n, 192), dtype=np.float64)
    Xs = np.empty((n, 384), dtype=np.float64)
    Bo = np.empty((n, 6), dtype=np.float64)
    Bs = np.empty((n, 6), dtype=np.float64)
    ni = np.empty(n, dtype=np.int32)
    for ii, (xo, xs, bo, bs, cnt) in zip(idxs, results):
        Xo[ii], Xs[ii], Bo[ii], Bs[ii], ni[ii] = xo, xs, bo, bs, cnt
    return Xo, Xs, Bo, Bs, ni


def _nuisance_block_for_spec(args: Tuple[HeadSpec, dict]):
    """Build real-stacked 2D FD nuisance Jacobian blocks (32 cols) for BOTH protocols for one shape."""
    spec, diel = args
    mesh = build_parametric_head_mesh(spec)
    fwd = ComplexCEMForward(mesh)
    g1, g2 = head_bg_admittivities(mesh, spec, diel)
    z1, z2 = diel["z1"] * spec.z_scale, diel["z2"] * spec.z_scale
    _, U1b, _ = fwd.solve_basis(g1, z1)
    _, U2b, _ = fwd.solve_basis(g2, z2)
    bases = {}
    for p in PROTOCOLS:
        v1b = extract_voltages(U1b, PAIRS[p])
        v2b = extract_voltages(U2b, PAIRS[p])
        bases[p] = (v2b / v1b, float(np.linalg.norm(v2b)))

    dth = np.deg2rad(0.25)
    dzr = 0.05
    cols = {p: [] for p in PROTOCOLS}
    for l in range(16):
        da = np.zeros(16)
        da[l] = dth
        mp = build_parametric_head_mesh(spec, delta_angles_rad=da)
        fp = ComplexCEMForward(mp)
        _, U1p, _ = fp.solve_basis(g1, z1)
        _, U2p, _ = fp.solve_basis(g2, z2)
        for p in PROTOCOLS:
            cb, n2 = bases[p]
            cols[p].append(to_real((extract_voltages(U2p, PAIRS[p]) - cb * extract_voltages(U1p, PAIRS[p])) / n2))
    for l in range(16):
        zv1 = np.full(16, z1, dtype=np.complex128)
        zv2 = np.full(16, z2, dtype=np.complex128)
        zv1[l] *= (1.0 + dzr)
        zv2[l] *= (1.0 + dzr)
        _, U1z, _ = fwd.solve_basis(g1, zv1)
        _, U2z, _ = fwd.solve_basis(g2, zv2)
        for p in PROTOCOLS:
            cb, n2 = bases[p]
            cols[p].append(to_real((extract_voltages(U2z, PAIRS[p]) - cb * extract_voltages(U1z, PAIRS[p])) / n2))
    return {p: np.column_stack(cols[p]) for p in PROTOCOLS}


def build_projector_suite(h0_spec: HeadSpec, m_train_specs: List[HeadSpec], diel: dict):
    """Build strictly train-only P_perp suite across both protocols."""
    all_specs = [h0_spec] + m_train_specs
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        blocks = list(ex.map(_nuisance_block_for_spec, [(sp, diel) for sp in all_specs]))

    projs: Dict[str, Dict[str, ProjectorSpec]] = {p: {} for p in PROTOCOLS}
    for p in PROTOCOLS:
        F_h0 = blocks[0][p]
        U0, s0, _ = np.linalg.svd(F_h0, full_matrices=False)
        projs[p]["H0_r24"] = ProjectorSpec("H0_r24", "hard", U0[:, :24].copy(), s0[:24].copy(), 0.0, 24.0, "H0_only")

        F_m = np.hstack([b[p] for b in blocks[1:]]) / np.sqrt(len(m_train_specs))
        Um, sm, _ = np.linalg.svd(F_m, full_matrices=False)
        for r in (24, 32, 48):
            name = f"Ens_M_r{r}"
            projs[p][name] = ProjectorSpec(name, "hard", Um[:, :r].copy(), sm[:r].copy(), 0.0, float(r), "Ens_M_train24")
        for tgt, nm in ((0.99, "Ens_M_soft_e99"), (0.995, "Ens_M_soft_e995")):
            lam, _, er = tune_soft_lambda(sm, target_supp_frac=tgt)
            projs[p][nm] = ProjectorSpec(nm, "soft", Um.copy(), sm.copy(), lam, er, "Ens_M_train24")
    return projs


def add_white_noise(X: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    sigma_elem = (10.0 ** (-snr_db / 20.0)) / np.sqrt(X.shape[1])
    return X + rng.normal(0.0, sigma_elem, size=X.shape)


def make_smooth_dipole_axis_real(M_real: int, proto: str) -> np.ndarray:
    """True rank-1 smooth spatial dipole drift mode matching stage3d_robust_pperp_faults & 19934632."""
    M = M_real // 2
    ph = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
    u_c = 0.85 + 0.35 * np.cos(ph) + 0.25 * np.sin(ph)
    u_r = np.concatenate([u_c * np.cos(0.45), u_c * np.sin(0.45)])
    return u_r / max(float(np.linalg.norm(u_r)), 1e-15)


def empirical_mean_corr(X_noise: np.ndarray) -> float:
    """Mean off-diagonal Pearson correlation across channels of residual matrix `(N, D)`."""
    C = np.corrcoef(X_noise, rowvar=False)
    mask = ~np.eye(C.shape[0], dtype=bool)
    vals = C[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if len(vals) else float("nan")


def compute_loc_metrics(pred_xy: np.ndarray, true_xy: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray):
    ang_p = np.mod(np.degrees(np.arctan2(pred_xy[:, 1], pred_xy[:, 0])), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy[:, 1], true_xy[:, 0])), 360.0)
    s8_p = (np.floor(ang_p / 45.0).astype(int)) % 8
    q4_p = (np.floor(ang_p / 90.0).astype(int)) % 4
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_err = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(ang_p - ang_t)))))
    pe_r = np.linalg.norm(pred_xy - true_xy, axis=1) / R_REF_MEAN
    return {
        "sec8": float(np.mean(d_sec == 0)),
        "sec8_pm1": float(np.mean(d_sec <= 1)),
        "quad4": float(np.mean(q4_p == true_q4)),
        "mae_deg": float(np.mean(ang_err)),
        "pe_r_med": float(np.median(pe_r)),
    }


def compute_s8_metrics(probs: np.ndarray, true_xy: np.ndarray, true_s8: np.ndarray, true_q4: np.ndarray):
    s8_p = np.argmax(probs, axis=1)
    d_sec = np.minimum((s8_p - true_s8) % 8, (true_s8 - s8_p) % 8)
    ang_c = (np.arange(8) + 0.5) * (2.0 * np.pi / 8.0)
    ang_p = np.mod(np.degrees(np.arctan2(probs @ np.sin(ang_c), probs @ np.cos(ang_c))), 360.0)
    ang_t = np.mod(np.degrees(np.arctan2(true_xy[:, 1], true_xy[:, 0])), 360.0)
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


def fit_baseline_norm_calibrator(scores_tr_null: np.ndarray, bp_tr_null: np.ndarray, scores_va_null: np.ndarray, bp_va_null: np.ndarray, alpha: float = 0.05):
    """Label-free calibration: predict log(null_score) from baseline reference voltage proxies via Ridge.

    Fit strictly on M_train + M_val NULL samples (zero lesions, zero test_* data).
    Returns callable `threshold(bp_in) -> array of shape (N,)`.
    """
    eps = 1e-18
    sc = StandardScaler().fit(bp_tr_null)
    Xtr = sc.transform(bp_tr_null)
    Xva = sc.transform(bp_va_null)
    ytr = np.log(np.maximum(scores_tr_null, eps))
    yva = np.log(np.maximum(scores_va_null, eps))
    best_a, best_mse = 10.0, float("inf")
    for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
        rg = Ridge(alpha=a).fit(Xtr, ytr)
        mse = float(np.mean((rg.predict(Xva) - yva) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    rg = Ridge(alpha=best_a).fit(Xtr, ytr)
    res_va = yva - rg.predict(Xva)
    q_res = conformal_quantile(res_va, alpha=alpha)

    def _th_fn(bp_in: np.ndarray) -> np.ndarray:
        return np.exp(rg.predict(sc.transform(bp_in)) + q_res)

    return _th_fn, {"ridge_alpha": best_a, "val_log_mse": best_mse, "q_res": q_res}


def build_tinygn_2d_bundle(spec_h0: HeadSpec, diel: dict, proto: str, proj: ProjectorSpec):
    mesh = build_parametric_head_mesh(spec_h0)
    fwd = ComplexCEMForward(mesh)
    g1, g2 = head_bg_admittivities(mesh, spec_h0, diel)
    z1, z2 = diel["z1"] * spec_h0.z_scale, diel["z2"] * spec_h0.z_scale
    phi1, U1, _ = fwd.solve_basis(g1, z1)
    phi2, U2, _ = fwd.solve_basis(g2, z2)
    pairs = PAIRS[proto]
    v1r, v2r = extract_voltages(U1, pairs), extract_voltages(U2, pairs)
    c_i = v2r / v1r
    n2 = float(np.linalg.norm(v2r))
    J1, J2 = fwd.compute_jacobian(phi1, pairs), fwd.compute_jacobian(phi2, pairs)
    roi = mesh.tri_region == 0
    J_fd_r = mat_to_real((J2[:, roi] - c_i[:, None] * J1[:, roi]) / n2)
    J_proj = proj.apply(J_fd_r.T).T
    P_grid, xy_g = build_polar_grid_projector_from_mesh(mesh, roi, r_brain=0.72, n_r=8, n_th=12)
    xy_phys = np.stack([xy_g[:, 0] * spec_h0.a, xy_g[:, 1] * spec_h0.b], axis=1)
    P_sum = np.where(P_grid > 0, 1.0, 0.0)
    J_g = J_proj @ P_sum.T
    s_col_ref = np.linalg.norm(J_g, axis=0)
    return {
        "xy_phys": xy_phys,
        "tikh_svd": build_weighted_tikh_svd(J_g, p=0.0, s_col_ref=s_col_ref),
    }


def _write_csv(path: Path, rows: List[dict]):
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

    # 0. Sanity gates
    checks = verify_shared_circcnn(eps=1e-6)
    assert all(checks[k] < 1e-10 for k in ("eq_bin_1el", "eq_2cls_1el", "eq_s8_2el", "eq_xy_1el", "eq_opp8_antipar"))
    assert checks["max_fd_grad_rel"] < 1e-5
    print(f"[Step 0] SharedEquivCircCNN checks PASS (max_grad={checks['max_fd_grad_rel']:.3e}, max_eq={max(checks[k] for k in ('eq_bin_1el','eq_2cls_1el','eq_s8_2el','eq_xy_1el','eq_opp8_antipar')):.3e})", flush=True)

    diel = load_dielectric_config()
    fams = make_head_families(rng)
    tr_ids = {s.shape_id for s in fams["M_train"]}
    va_ids = {s.shape_id for s in fams["M_val"]}
    te_ids = {s.shape_id for s in fams["test_ID"] + fams["test_OOD_shape"] + fams["test_OOD_thick"] + fams["test_OOD_rot"]}
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)
    assert fams["H0"][0].shape_id not in (tr_ids | va_ids | te_ids)

    # 1. Sample test splits FIRST for strict spatial disjointness
    test_items: Dict[str, List[dict]] = {}
    test_xy_list: List[tuple] = []
    specs_plan = [
        ("test_ID", fams["test_ID"], 120, 80),
        ("test_OOD_shape", fams["test_OOD_shape"], 120, 80),
        ("test_OOD_thick", fams["test_OOD_thick"], 80, 80),
    ]
    for sname, slist, nl, nn in specs_plan:
        items = []
        bg_pool = [_sample_bg_variant(slist[i % len(slist)], rng) for i in range(max(len(slist), 4))]
        for i in range(nl):
            it = _sample_lesion_sample(bg_pool[i % len(bg_pool)], sname, rng, None)
            items.append(it)
            test_xy_list.append((it["cx"], it["cy"]))
        for i in range(nn):
            items.append(_sample_null_sample(bg_pool[i % len(bg_pool)], sname, rng))
        test_items[sname] = items

    rot_items = []
    for sp, nl, nn, stag in [
        (fams["test_OOD_rot"][0], 40, 20, "test_OOD_rot_1el"),
        (fams["test_OOD_rot"][1], 20, 10, "test_OOD_rot_offgrid"),
        (fams["test_OOD_rot"][2], 20, 10, "test_OOD_rot_offgrid"),
    ]:
        sp_bg = _sample_bg_variant(sp, rng)
        for _ in range(nl):
            it = _sample_lesion_sample(sp_bg, stag, rng, None)
            rot_items.append(it)
            test_xy_list.append((it["cx"], it["cy"]))
        for _ in range(nn):
            rot_items.append(_sample_null_sample(sp_bg, stag, rng))
    test_items["test_OOD_rot"] = rot_items
    forbidden_xy = np.asarray(test_xy_list, dtype=np.float64)

    # Sample M_train (24 shapes: 1,350 + 450 = 1,800) & M_val (12 shapes: 400 + 200 = 600)
    m_tr_bgs = [_sample_bg_variant(sp, rng) for sp in fams["M_train"]]
    m_va_bgs = [_sample_bg_variant(sp, rng) for sp in fams["M_val"]]
    m_tr = [_sample_lesion_sample(m_tr_bgs[i % 24], "M_train", rng, forbidden_xy) for i in range(1350)] + [
        _sample_null_sample(m_tr_bgs[i % 24], "M_train", rng) for i in range(450)
    ]
    m_va = [_sample_lesion_sample(m_va_bgs[i % 12], "M_val", rng, forbidden_xy) for i in range(400)] + [
        _sample_null_sample(m_va_bgs[i % 12], "M_val", rng) for i in range(200)
    ]

    # Spatial disjointness check
    tr_xy = np.array([(it["cx"], it["cy"]) for it in m_tr + m_va if it["is_anom"] == 1])
    min_d = float("inf")
    for k in range(0, len(forbidden_xy), 50):
        d2 = np.sum((forbidden_xy[k:k+50, None, :] - tr_xy[None, :, :]) ** 2, axis=2)
        min_d = min(min_d, float(np.sqrt(np.min(d2))))
    assert min_d >= 0.00149, f"Spatial leak! min_d={min_d}"
    print(f"[Step 1] Splits OK: min test<->train/val lesion dist = {min_d*1e3:.3f} mm", flush=True)

    # Solve exact nonlinear 2D CEM for all splits
    t_gen = time.perf_counter()
    split_bundles = [
        ("M_train", m_tr),
        ("M_val", m_va),
        ("test_ID", test_items["test_ID"]),
        ("test_OOD_shape", test_items["test_OOD_shape"]),
        ("test_OOD_thick", test_items["test_OOD_thick"]),
        ("test_OOD_rot", test_items["test_OOD_rot"]),
    ]
    data_raw: Dict[str, Dict[str, np.ndarray]] = {}
    meta_rows = []
    for name, items in split_bundles:
        xo, xs, bo, bs, ni = solve_split_parallel(items, diel, n_workers=N_WORKERS)
        data_raw[name] = {
            "opp_unique_d8": xo, "skip5_d6": xs,
            "bp_opp_unique_d8": bo, "bp_skip5_d6": bs,
            "y_bin": np.array([it["is_anom"] for it in items], dtype=int),
            "y_2cls": np.array([it["y_2cls"] for it in items], dtype=int),
            "p_type": np.array([it["p_type"] for it in items], dtype=object),
            "s8": np.array([it["sector8"] for it in items], dtype=int),
            "q4": np.array([it["quad4"] for it in items], dtype=int),
            "xy": np.array([(it["cx"], it["cy"]) for it in items], dtype=np.float64),
            "rho": np.array([it["rho"] for it in items], dtype=np.float64),
            "subsplit": np.array([it["split"] for it in items], dtype=object),
            "shape_id": np.array([it["shape_id"] for it in items], dtype=object),
            "t_skull_rel": np.array([it["spec_dict"]["t_skull_rel"] for it in items], dtype=np.float64),
            "t_scalp_rel": np.array([it["spec_dict"]["t_scalp_rel"] for it in items], dtype=np.float64),
        }
        rho_a = data_raw[name]["rho"][data_raw[name]["y_bin"] == 1]
        assert float(np.min(rho_a)) >= RHO_MIN - 1e-9 and float(np.max(rho_a)) <= RHO_MAX + 1e-9
        for it, cnt in zip(items, ni):
            sd = it["spec_dict"]
            meta_rows.append({
                "split": it["split"], "shape_id": it["shape_id"], "is_anom": it["is_anom"],
                "p_type": it["p_type"], "y_2cls": it["y_2cls"], "cx_m": f"{it['cx']:.6f}",
                "cy_m": f"{it['cy']:.6f}", "r_inc_mm": f"{it['r_inc_m']*1e3:.3f}",
                "rho": f"{it['rho']:.4f}", "sector8": it["sector8"], "quad4": it["quad4"],
                "a_m": f"{sd['a']:.5f}", "b_m": f"{sd['b']:.5f}",
                "t_scalp_rel": f"{sd['t_scalp_rel']:.4f}", "t_skull_rel": f"{sd['t_skull_rel']:.4f}",
                "t_csf_rel": f"{sd['t_csf_rel']:.4f}", "rot_deg": f"{sd['rot_deg']:.2f}",
                "fine": int(sd["fine"]), "n_el_inc": int(cnt),
            })
        print(f"  Solved {name:14s}: N={len(items):4d} (anom={int(data_raw[name]['y_bin'].sum()):4d}, null={int((1-data_raw[name]['y_bin']).sum()):3d}, rho=[{rho_a.min():.3f},{rho_a.max():.3f}])", flush=True)
    _write_csv(OUT_DIR / "results" / "exp1_splits_meta.csv", meta_rows)
    t_gen_s = time.perf_counter() - t_gen
    print(f"[Step 1] Data generation done in {t_gen_s:.1f} s", flush=True)

    # 2. Build train-only P_perp suite
    t_pp = time.perf_counter()
    projs = build_projector_suite(fams["H0"][0], fams["M_train"], diel)
    t_pp_s = time.perf_counter() - t_pp
    print(f"[Exp 1] Built 6 P_perp projectors x 2 protocols (24 M_train shapes) in {t_pp_s:.1f} s", flush=True)

    # Baseline-proxy correlation with t_skull_rel & t_scalp_rel (fit/check on M_train+M_val, read-only check on OOD_thick)
    bp_names = ["log_norm_V2", "log_norm_V1", "log_ratio_V2_V1", "log_DR_V2", "cv_abs_V2", "mean_phase_V2V1"]
    bp_corr: Dict[str, dict] = {}
    for p in PROTOCOLS:
        bp_corr[p] = {}
        for grp, snames in [("M_train_val", ("M_train", "M_val")), ("OOD_thick_diag", ("test_OOD_thick",))]:
            B_all = np.vstack([data_raw[s][f"bp_{p}"] for s in snames])
            sk_all = np.concatenate([data_raw[s]["t_skull_rel"] for s in snames])
            sc_all = np.concatenate([data_raw[s]["t_scalp_rel"] for s in snames])
            bp_corr[p][grp] = {
                nm: {
                    "r_skull": float(np.corrcoef(B_all[:, j], sk_all)[0, 1]),
                    "r_scalp": float(np.corrcoef(B_all[:, j], sc_all)[0, 1]),
                }
                for j, nm in enumerate(bp_names)
            }

    # Exp 1A: Null suppression ratio & per-pathology lesion retention %
    ret_rows = []
    win_pperp: Dict[str, str] = {}
    for p in PROTOCOLS:
        best_score = -1.0
        best_name = "Ens_M_r32"
        for pname, proj in projs[p].items():
            # Null suppression across splits
            supp_map = {}
            for sn in ("M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                Xn = data_raw[sn][p][data_raw[sn]["y_bin"] == 0]
                raw_rms = float(np.sqrt(np.mean(np.sum(Xn ** 2, axis=1))))
                pr_rms = float(np.sqrt(np.mean(np.sum(proj.apply(Xn) ** 2, axis=1))))
                supp_map[sn] = (raw_rms * 100.0, pr_rms * 100.0, raw_rms / max(pr_rms, 1e-18))

            # Per-pathology lesion retention on M_val, test_ID, test_OOD_thick
            for sn in ("M_val", "test_ID", "test_OOD_thick"):
                d = data_raw[sn]
                for pt in ("all", "hem_clot", "gbm", "edema"):
                    mk = (d["y_bin"] == 1) if pt == "all" else ((d["y_bin"] == 1) & (d["p_type"] == pt))
                    X_sub = d[p][mk]
                    n_raw = np.linalg.norm(X_sub, axis=1)
                    n_pr = np.linalg.norm(proj.apply(X_sub), axis=1)
                    ret_pct = float(np.mean(n_pr / np.maximum(n_raw, 1e-18)) * 100.0)
                    ret_rows.append({
                        "protocol": p, "projector": pname, "kind": proj.kind, "eff_rank": round(proj.eff_rank, 2),
                        "split": sn, "pathology": pt, "n": int(mk.sum()),
                        "ret_pct_mean": round(ret_pct, 3),
                        "ret_pct_p10": round(float(np.percentile(n_pr / np.maximum(n_raw, 1e-18) * 100.0, 10)), 3),
                        "null_supp_M_val": round(supp_map["M_val"][2], 3),
                        "null_supp_ID": round(supp_map["test_ID"][2], 3),
                        "null_supp_OOD_shape": round(supp_map["test_OOD_shape"][2], 3),
                        "null_supp_OOD_thick": round(supp_map["test_OOD_thick"][2], 3),
                        "null_supp_OOD_rot": round(supp_map["test_OOD_rot"][2], 3),
                        "null_rms_OOD_thick_pct": round(supp_map["test_OOD_thick"][1], 5),
                    })
                    if sn == "M_val" and pname != "H0_r24":
                        pass
            # Strictly M_val-only selection rule:
            # Highest M_val null suppression among Ens_M_* with BOTH M_val gbm & edema mean retention >= 50%!
            if pname != "H0_r24":
                mv = [r for r in ret_rows if r["protocol"] == p and r["projector"] == pname and r["split"] == "M_val"]
                r_gbm = next(r["ret_pct_mean"] for r in mv if r["pathology"] == "gbm")
                r_ede = next(r["ret_pct_mean"] for r in mv if r["pathology"] == "edema")
                supp_mv = mv[0]["null_supp_M_val"]
                if r_gbm >= 50.0 and r_ede >= 50.0 and supp_mv > best_score:
                    best_score = supp_mv
                    best_name = pname
        win_pperp[p] = best_name
        print(f"  [Exp 1] M_val-selected winning P_perp for {p}: {best_name} (M_val null_supp={best_score:.2f}x)", flush=True)
    _write_csv(OUT_DIR / "results" / "exp1_pperp_retention_and_null_supp.csv", ret_rows)

    # Exp 1B: Specificity calibration on ALL 6 projectors at 68 & 75 dB (norm-energy score ||P_perp x||_2, zero labels!)
    cal_rows = []
    for p in PROTOCOLS:
        for snr_db in (68.0, 75.0):
            nrng = np.random.default_rng(SEED + 5000 + int(snr_db) * 10 + (0 if p == "opp_unique_d8" else 1))
            # Pre-generate noise draws once per protocol/SNR for apples-to-apples comparison
            noisy_raw = {}
            for sn in ("M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                if sn in ("M_train", "M_val"):
                    noisy_raw[sn] = [add_white_noise(data_raw[sn][p], snr_db, nrng)]
                else:
                    noisy_raw[sn] = [add_white_noise(data_raw[sn][p], snr_db, nrng) for _ in range(N_MC_TEST)]
            for pname, proj in projs[p].items():
                sc_tr = np.linalg.norm(proj.apply(noisy_raw["M_train"][0]), axis=1)
                sc_va = np.linalg.norm(proj.apply(noisy_raw["M_val"][0]), axis=1)
                nm_tr = data_raw["M_train"]["y_bin"] == 0
                nm_va = data_raw["M_val"]["y_bin"] == 0
                th_v95 = float(np.quantile(sc_va[nm_va], 0.95))
                th_conf = conformal_quantile(sc_va[nm_va], alpha=0.05)
                # Shape-stratified max95 across 12 M_val shapes (label-free conservative bound)
                va_sh = data_raw["M_val"]["shape_id"][nm_va]
                per_sh_q = [float(np.quantile(sc_va[nm_va][va_sh == sid], 0.95)) for sid in np.unique(va_sh)]
                th_shmax = float(np.max(per_sh_q))
                bn_fn, _ = fit_baseline_norm_calibrator(
                    sc_tr[nm_tr], data_raw["M_train"][f"bp_{p}"][nm_tr],
                    sc_va[nm_va], data_raw["M_val"][f"bp_{p}"][nm_va], alpha=0.05,
                )
                for cal_name, th_mode in [
                    ("val_th_95", th_v95),
                    ("conformal_95", th_conf),
                    ("shape_max95_Mval", th_shmax),
                    ("baseline_norm_cal", bn_fn),
                ]:
                    for sn in ("M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                        d = data_raw[sn]
                        bp = d[f"bp_{p}"]
                        th_use = th_mode(bp) if callable(th_mode) else th_mode
                        mets = [eval_bin_score(np.linalg.norm(proj.apply(dr), axis=1), d["y_bin"], th_use) for dr in noisy_raw[sn]]
                        cal_rows.append({
                            "protocol": p, "snr_db": snr_db, "projector": pname,
                            "calibration": cal_name, "split": sn, "score_type": "norm_energy",
                            "n_mc": len(noisy_raw[sn]),
                            "auroc": round(float(np.mean([m["auroc"] for m in mets])), 5),
                            "recall_at_th": round(float(np.mean([m["recall_at_th"] for m in mets])), 5),
                            "actual_spec": round(float(np.mean([m["actual_spec"] for m in mets])), 5),
                            "th_med": round(float(np.median(th_use)) if callable(th_mode) else float(th_use), 7),
                        })
    _write_csv(OUT_DIR / "results" / "exp1_ood_spec_calibration.csv", cal_rows)

    # ------------------------------------------------------------------
    # Exp 2: CircCNN_shared vs CircCNN_unshared_cond vs TinyGN vs LogReg
    # Compare H0_r24 baseline vs winning Ens_M_* under Regime M!
    # ------------------------------------------------------------------
    t_exp2 = time.perf_counter()
    eval_splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot", "test_OOD_rot_1el", "test_OOD_rot_offgrid"]
    exp2_rows = []
    budget_rows = []
    curve_rows = []
    cal_neural_rows = []
    exp3_rows = []
    exp3_axis_log = []

    # Footprints (protocol-independent ring tensor (16, 24)!)
    fp_sh8 = SharedEquivCircCNN(24, H1=8, H2=8, Hh=8, include_xy=True).footprint()
    fp_sh12 = SharedEquivCircCNN(24, H1=12, H2=12, Hh=8, include_xy=True).footprint()
    fp_ub = EquivCircCNN(24, "binary", H1=8, H2=8, Hh=8).footprint()
    fp_us = EquivCircCNN(24, "sector8", H1=8, H2=8, Hh=8).footprint()
    fp_uc = EquivCircCNN(24, "2class", H1=8, H2=8, Hh=8).footprint()
    fp_ux = EquivCircCNN(24, "xy", H1=8, H2=8, Hh=8).footprint()
    unsh_3h_macs = fp_ub["macs"] + fp_us["macs"] + fp_uc["macs"]
    unsh_cond_exp_macs = fp_ub["macs"] + 0.05 * (fp_us["macs"] + fp_uc["macs"])  # at 5% FPR
    unsh_3h_bytes = fp_ub["est_int8_bytes"] + fp_us["est_int8_bytes"] + fp_uc["est_int8_bytes"]

    for p in PROTOCOLS:
        M_real = 192 if p == "opp_unique_d8" else 384
        tgn_b = 12 * (96 + M_real) + 8 * 12 + 8 * 96 + 4
        tgn_m = 12 * (96 + M_real)
        budget_rows.extend([
            {"protocol": p, "model": "CircCNN_unshared_cond", "n_heads": "3 (bin+s8+2cls)", "est_int8_bytes": unsh_3h_bytes, "macs_worst": unsh_3h_macs, "macs_expected_fpr5": round(unsh_cond_exp_macs, 1), "under_24kib": unsh_3h_bytes <= 24576, "under_35k_macs_worst": unsh_3h_macs <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "CircCNN_shared_H8", "n_heads": "3 (bin+s8+2cls)", "est_int8_bytes": fp_sh8["est_int8_bytes_3head"], "macs_worst": fp_sh8["macs_3head_worst"], "macs_expected_fpr5": round(fp_sh8["trunk_macs"] + fp_sh8["bin_macs"] + 0.05*(fp_sh8["s8_macs"] + fp_sh8["cls2_macs"]), 1), "under_24kib": fp_sh8["est_int8_bytes_3head"] <= 24576, "under_35k_macs_worst": fp_sh8["macs_3head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "CircCNN_shared_H8", "n_heads": "4 (bin+s8+2cls+xy)", "est_int8_bytes": fp_sh8["est_int8_bytes_4head"], "macs_worst": fp_sh8["macs_4head_worst"], "macs_expected_fpr5": round(fp_sh8["trunk_macs"] + fp_sh8["bin_macs"] + 0.05*(fp_sh8["s8_macs"] + fp_sh8["cls2_macs"] + fp_sh8["xy_macs"]), 1), "under_24kib": fp_sh8["est_int8_bytes_4head"] <= 24576, "under_35k_macs_worst": fp_sh8["macs_4head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "CircCNN_shared_H12", "n_heads": "4 (bin+s8+2cls+xy)", "est_int8_bytes": fp_sh12["est_int8_bytes_4head"], "macs_worst": fp_sh12["macs_4head_worst"], "macs_expected_fpr5": round(fp_sh12["trunk_macs"] + fp_sh12["bin_macs"] + 0.05*(fp_sh12["s8_macs"] + fp_sh12["cls2_macs"] + fp_sh12["xy_macs"]), 1), "under_24kib": fp_sh12["est_int8_bytes_4head"] <= 24576, "under_35k_macs_worst": fp_sh12["macs_4head_worst"] <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
            {"protocol": p, "model": "TinyGN_grid96_k12", "n_heads": "xy (centroid)", "est_int8_bytes": tgn_b, "macs_worst": tgn_m, "macs_expected_fpr5": tgn_m, "under_24kib": tgn_b <= 24576, "under_35k_macs_worst": tgn_m <= 35000, "byte_scope": ESTIMATED_INT8_BYTES_TAG},
        ])

    for proto in PROTOCOLS:
        pperp_list = ["H0_r24", win_pperp[proto]] if win_pperp[proto] != "H0_r24" else ["H0_r24"]
        tgn_bundles = {pp: build_tinygn_2d_bundle(fams["H0"][0], diel, proto, projs[proto][pp]) for pp in pperp_list}
        M_real = 192 if proto == "opp_unique_d8" else 384

        for pp_name in pperp_list:
            proj = projs[proto][pp_name]
            # Pre-project clean arrays
            Xp = {sn: proj.apply(data_raw[sn][proto]) for sn in ("M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot")}
            tgn = tgn_bundles[pp_name]

            for snr_db in SNRS_DB:
                nrng = np.random.default_rng(SEED + int(snr_db) * 100 + (0 if proto == "opp_unique_d8" else 31) + (0 if pp_name == "H0_r24" else 7))
                Xtr = add_white_noise(Xp["M_train"], snr_db, nrng)
                Xva = add_white_noise(Xp["M_val"], snr_db, nrng)
                X_te_mc = {sn: [add_white_noise(Xp[sn], snr_db, nrng) for _ in range(N_MC_TEST)] for sn in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot")}

                yb_tr, yb_va = data_raw["M_train"]["y_bin"], data_raw["M_val"]["y_bin"]
                ma_tr, ma_va = yb_tr == 1, yb_va == 1
                c2_tr, c2_va = data_raw["M_train"]["y_2cls"], data_raw["M_val"]["y_2cls"]
                s8_tr, s8_va = data_raw["M_train"]["s8"], data_raw["M_val"]["s8"]
                q4_tr, q4_va = data_raw["M_train"]["q4"], data_raw["M_val"]["q4"]
                xy_tr, xy_va = data_raw["M_train"]["xy"], data_raw["M_val"]["xy"]
                xy_tr_n, xy_va_n = xy_tr / R_REF_MEAN, xy_va / R_REF_MEAN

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
                    lm = compute_loc_metrics(rg_xy.predict(Xa) * R_REF_MEAN, d_xy[ma], d_s8[ma], d_q4[ma])
                    b2 = float(balanced_accuracy_score(d_c2[ma], lr_2c.predict(Xa)))
                    return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                for lbl, Xin, d_key in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                    d = data_raw[d_key]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "LogReg_Ridge", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_lr(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"])})
                for sname in eval_splits:
                    src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d = data_raw[src]
                    mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                    ms = [_eval_lr(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy"][mk]) for dr in X_te_mc[src]]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "LogReg_Ridge", "quant": "fp32", "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 2. TinyGN_grid96_k12 (lam_rel=10.0 damped, N_MC=20 fp32 & int8_sim) ---
                U_t, sv_t, Vt_t, sc_t, tr_t = tgn["tikh_svd"]
                R_full = projector_from_svd(U_t, sv_t, Vt_t, sc_t, tr_t, lam_rel=10.0)
                Uf, Vf = compress_projector_svd(R_full, rank=12)
                R_k12 = Uf @ Vf
                th_tgn = float(np.quantile(np.linalg.norm((R_k12 @ Xva.T)[:, yb_va == 0], axis=0), 0.95))

                def _eval_tgn(Xin, d_yb, d_s8, d_q4, d_xy, quant="fp32"):
                    ma = d_yb == 1
                    if quant == "fp32":
                        imgs = R_k12 @ Xin.T
                        bm = eval_bin_score(np.linalg.norm(imgs, axis=0), d_yb, th_tgn)
                        pxy = centroid_from_ds(np.abs(imgs[:, ma]), tgn["xy_phys"], thresh_frac=0.5, power=2.0)
                    else:
                        pxy, _, _ = eval_svd_int8_sim(Uf, Vf, Xin[ma], tgn["xy_phys"], th=0.5, power=2.0)
                        bm = {"auroc": float("nan"), "recall_at_th": float("nan"), "actual_spec": float("nan")}
                    lm = compute_loc_metrics(pxy, d_xy[ma], d_s8[ma], d_q4[ma])
                    return {**bm, **lm, "bal2": float("nan")}

                for lbl, Xin, d_key in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                    d = data_raw[d_key]
                    exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "TinyGN_damped10", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_tgn(Xin, d["y_bin"], d["s8"], d["q4"], d["xy"], "fp32")})
                for sname in eval_splits:
                    src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                    d = data_raw[src]
                    mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                    for qt in ("fp32", "int8_sim"):
                        if qt == "int8_sim" and sname not in ("test_ID", "test_OOD_shape", "test_OOD_thick"):
                            continue
                        ms = [_eval_tgn(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["xy"][mk], qt) for dr in X_te_mc[src]]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "TinyGN_damped10", "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 3. CircCNN_unshared_cond (4 separate H=8 heads, only for winning P_perp + 68/75 dB H0) ---
                Rtr = make_ring_tensor(Xtr, proto)
                Rva = make_ring_tensor(Xva, proto)
                run_unsh = (pp_name == win_pperp[proto]) or (snr_db == 75.0)
                if run_unsh:
                    ub = EquivCircCNN(24, "binary", H1=8, H2=8, Hh=8, k=3, seed=SEED)
                    ub.fit(Rtr, yb_tr, Rva, yb_va, epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED)
                    us = EquivCircCNN(24, "sector8", H1=8, H2=8, Hh=8, k=3, seed=SEED + 1)
                    us.fit(Rtr[ma_tr], s8_tr[ma_tr], Rva[ma_va], s8_va[ma_va], epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 1)
                    uc = EquivCircCNN(24, "2class", H1=8, H2=8, Hh=8, k=3, seed=SEED + 2)
                    uc.fit(Rtr[ma_tr], c2_tr[ma_tr], Rva[ma_va], c2_va[ma_va], epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 2)
                    ux = EquivCircCNN(24, "xy", H1=8, H2=8, Hh=8, k=3, seed=SEED + 3)
                    ux.fit(Rtr[ma_tr], xy_tr_n[ma_tr], Rva[ma_va], xy_va_n[ma_va], epochs=60, batch_size=64, lr=4e-3, weight_decay=5e-4, seed=SEED + 3)
                    th_u = float(np.quantile(ub.predict(Rva[yb_va == 0]), 0.95))
                    qu_b, qu_s, qu_c, qu_x = ub.quantize_int8(), us.quantize_int8(), uc.quantize_int8(), ux.quantize_int8()

                    def _eval_unsh(Xin, d_yb, d_s8, d_q4, d_c2, d_xy, quant="fp32"):
                        Rin = make_ring_tensor(Xin, proto)
                        ma = d_yb == 1
                        if quant == "fp32":
                            pb, ps, pc, px = ub.predict(Rin), us.predict(Rin[ma]), uc.predict(Rin[ma]), ux.predict(Rin[ma]) * R_REF_MEAN
                        else:
                            pb = ub.predict_int8_sim(Rin, qu_b)
                            ps = us.predict_int8_sim(Rin[ma], qu_s)
                            pc = uc.predict_int8_sim(Rin[ma], qu_c)
                            px = ux.predict_int8_sim(Rin[ma], qu_x) * R_REF_MEAN
                        bm = eval_bin_score(pb, d_yb, th_u)
                        sm = compute_s8_metrics(ps, d_xy[ma], d_s8[ma], d_q4[ma])
                        lm = compute_loc_metrics(px, d_xy[ma], d_s8[ma], d_q4[ma])
                        b2 = float(balanced_accuracy_score(d_c2[ma], (pc >= 0.5).astype(int)))
                        return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                    for lbl, Xin, d_key in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                        d = data_raw[d_key]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "CircCNN_unshared_cond", "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_unsh(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"], "fp32")})
                    for sname in eval_splits:
                        src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                        d = data_raw[src]
                        mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                        for qt in ("fp32", "int8_sim"):
                            if qt == "int8_sim" and sname not in ("test_ID", "test_OOD_shape", "test_OOD_thick"):
                                continue
                            ms = [_eval_unsh(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy"][mk], qt) for dr in X_te_mc[src]]
                            exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": "CircCNN_unshared_cond", "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                # --- 4. SharedEquivCircCNN (H=8 primary, plus H=12 on winning P_perp!) ---
                sh_configs = [("CircCNN_shared_H8", 8)]
                if pp_name == win_pperp[proto]:
                    sh_configs.append(("CircCNN_shared_H12", 12))

                for m_lbl, h_dim in sh_configs:
                    net = SharedEquivCircCNN(24, H1=h_dim, H2=h_dim, Hh=8, k=3, include_xy=True, seed=SEED)
                    hist = net.fit(
                        Rtr, yb_tr, c2_tr, s8_tr, xy_tr_n,
                        Rva, yb_va, c2_va, s8_va, xy_va_n,
                        epochs=75, batch_size=64, lr=4e-3, weight_decay=5e-4,
                        w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, seed=SEED,
                    )
                    if snr_db == 75.0 and pp_name == win_pperp[proto]:
                        for r_h in hist:
                            curve_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, **r_h})

                    p_tr_b = net.predict(Rtr)["bin"]
                    p_va_b = net.predict(Rva)["bin"]
                    th_v95 = float(np.quantile(p_va_b[yb_va == 0], 0.95))
                    th_conf = conformal_quantile(p_va_b[yb_va == 0], alpha=0.05)
                    qnet = net.quantize_int8()

                    def _eval_sh(Xin, d_yb, d_s8, d_q4, d_c2, d_xy, quant="fp32", th_override=None):
                        Rin = make_ring_tensor(Xin, proto)
                        ma = d_yb == 1
                        out = net.predict(Rin) if quant == "fp32" else net.predict_int8_sim(Rin, qnet)
                        bm = eval_bin_score(out["bin"], d_yb, th_v95 if th_override is None else th_override)
                        sm = compute_s8_metrics(out["s8"][ma], d_xy[ma], d_s8[ma], d_q4[ma])
                        lm = compute_loc_metrics(out["xy"][ma] * R_REF_MEAN, d_xy[ma], d_s8[ma], d_q4[ma])
                        b2 = float(balanced_accuracy_score(d_c2[ma], (out["2cls"][ma] >= 0.5).astype(int)))
                        return {**bm, "sec8": sm["sec8"], "sec8_pm1": sm["sec8_pm1"], "quad4": sm["quad4"], "mae_deg": sm["mae_deg"], "pe_r_med": lm["pe_r_med"], "bal2": b2}

                    for lbl, Xin, d_key in [("train", Xtr, "M_train"), ("val", Xva, "M_val")]:
                        d = data_raw[d_key]
                        exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, "quant": "fp32", "split": lbl, "n_mc": 1, **_eval_sh(Xin, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"], "fp32")})
                    for sname in eval_splits:
                        src = "test_OOD_rot" if sname.startswith("test_OOD_rot_") else sname
                        d = data_raw[src]
                        mk = (d["subsplit"] == sname) if sname.startswith("test_OOD_rot_") else np.ones(len(d["y_bin"]), dtype=bool)
                        for qt in ("fp32", "int8_sim"):
                            if qt == "int8_sim" and sname not in ("test_ID", "test_OOD_shape", "test_OOD_thick"):
                                continue
                            ms = [_eval_sh(dr[mk], d["y_bin"][mk], d["s8"][mk], d["q4"][mk], d["y_2cls"][mk], d["xy"][mk], qt) for dr in X_te_mc[src]]
                            exp2_rows.append({"protocol": proto, "projector": pp_name, "snr_db": snr_db, "model": m_lbl, "quant": qt, "split": sname, "n_mc": N_MC_TEST, **{k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}})

                    # Neural specificity calibration comparison at 68 & 75 dB for CircCNN_shared_H8
                    if m_lbl == "CircCNN_shared_H8" and snr_db in (68.0, 75.0):
                        nm_tr = yb_tr == 0
                        nm_va = yb_va == 0
                        va_sh = data_raw["M_val"]["shape_id"][nm_va]
                        th_shmax = float(np.max([np.quantile(p_va_b[nm_va][va_sh == sid], 0.95) for sid in np.unique(va_sh)]))
                        bn_fn, _ = fit_baseline_norm_calibrator(
                            np.maximum(p_tr_b[nm_tr], 1e-6), data_raw["M_train"][f"bp_{proto}"][nm_tr],
                            np.maximum(p_va_b[nm_va], 1e-6), data_raw["M_val"][f"bp_{proto}"][nm_va], alpha=0.05,
                        )
                        for cname, th_m in [("val_th_95", th_v95), ("conformal_95", th_conf), ("shape_max95_Mval", th_shmax), ("baseline_norm_cal", bn_fn)]:
                            for sn in ("test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"):
                                d = data_raw[sn]
                                th_u = np.clip(th_m(d[f"bp_{proto}"]), 0.0, 1.0) if callable(th_m) else th_m
                                ms = [eval_bin_score(net.predict(make_ring_tensor(dr, proto))["bin"], d["y_bin"], th_u) for dr in X_te_mc[sn]]
                                cal_neural_rows.append({
                                    "protocol": proto, "snr_db": snr_db, "projector": pp_name, "model": m_lbl,
                                    "calibration": cname, "split": sn, "score_type": "neural_prob", "n_mc": N_MC_TEST,
                                    "auroc": round(float(np.mean([m["auroc"] for m in ms])), 5),
                                    "recall_at_th": round(float(np.mean([m["recall_at_th"] for m in ms])), 5),
                                    "actual_spec": round(float(np.mean([m["actual_spec"] for m in ms])), 5),
                                    "th_med": round(float(np.median(th_u)) if callable(th_m) else float(th_u), 5),
                                })

                    # --- Exp 3: rank1_detrend with cal_frames Fix (winning P_perp, H8, 68 & 75 dB) ---
                    if m_lbl == "CircCNN_shared_H8" and pp_name == win_pperp[proto] and snr_db in (68.0, 75.0):
                        u_post = make_smooth_dipole_axis_real(M_real, proto)
                        # Project u_drift through P_perp for post-P_perp realistic mode check, plus keep raw u_post!
                        u_raw = u_post.copy()
                        u_pperp_mode = proj.apply(u_raw)
                        u_pperp_mode /= max(float(np.linalg.norm(u_pperp_mode)), 1e-15)
                        sig_w = 10.0 ** (-snr_db / 20.0)
                        drng = np.random.default_rng(SEED + 9000 + int(snr_db) + (0 if proto == "opp_unique_d8" else 5))
                        null_val_raw = data_raw["M_val"][proto][yb_va == 0]
                        null_val_p = Xp["M_val"][yb_va == 0]

                        for space in ("post_pperp", "pre_pperp"):
                            u_true = u_pperp_mode if space == "post_pperp" else u_raw
                            for alpha in (0.0, 2.0, 4.0):
                                # Build 32 disjoint null drift-calibration frames per MC draw
                                for sn in ("test_OOD_shape", "test_OOD_thick"):
                                    d = data_raw[sn]
                                    base_te = Xp[sn] if space == "post_pperp" else d[proto]
                                    base_va = null_val_p if space == "post_pperp" else null_val_raw
                                    # Generate N_MC_TEST paired noisy+drift test batches and disjoint cal bursts
                                    acc_m: Dict[str, List[dict]] = {m: [] for m in ("raw", "blind_cal_None", "cal_K8", "cal_K16", "cal_K32")}
                                    cos_acc: Dict[str, List[float]] = {m: [] for m in ("blind_cal_None", "cal_K8", "cal_K16", "cal_K32")}
                                    emp_r_list = []
                                    for mc_i in range(N_MC_TEST):
                                        n_te = add_white_noise(np.zeros_like(base_te), snr_db, drng)
                                        amp_te = drng.normal(0.0, alpha * sig_w, size=(base_te.shape[0], 1))
                                        drift_te = amp_te * u_true[None, :]
                                        if mc_i == 0 and sn == "test_OOD_shape":
                                            emp_r_list.append(empirical_mean_corr(n_te + drift_te))
                                        X_te_d = base_te + n_te + drift_te

                                        # Disjoint K=32 null drift burst from M_val nulls (ZERO lesions, ZERO test reuse!)
                                        idx_c = drng.choice(len(base_va), size=32, replace=False)
                                        n_c = add_white_noise(np.zeros((32, M_real)), snr_db, drng)
                                        amp_c = drng.normal(0.0, alpha * sig_w, size=(32, 1))
                                        X_cal32 = base_va[idx_c] + n_c + amp_c * u_true[None, :]

                                        # (a) raw
                                        Xp_raw = X_te_d if space == "post_pperp" else proj.apply(X_te_d)
                                        acc_m["raw"].append(_eval_sh(Xp_raw, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"], "fp32"))

                                        # (b) blind_cal_None (Opsi B trap!)
                                        Xd_bl, u_bl = rank1_detrend(X_te_d, cal_frames=None)
                                        cos_acc["blind_cal_None"].append(abs(float(np.dot(u_bl, u_true))))
                                        Xp_bl = Xd_bl if space == "post_pperp" else proj.apply(Xd_bl)
                                        acc_m["blind_cal_None"].append(_eval_sh(Xp_bl, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"], "fp32"))

                                        # (c) cal_frames K in {8, 16, 32}
                                        for K in (8, 16, 32):
                                            mk_k = f"cal_K{K}"
                                            Xd_c, u_c = rank1_detrend(X_te_d, cal_frames=X_cal32[:K])
                                            cos_acc[mk_k].append(abs(float(np.dot(u_c, u_true))))
                                            Xp_c = Xd_c if space == "post_pperp" else proj.apply(Xd_c)
                                            acc_m[mk_k].append(_eval_sh(Xp_c, d["y_bin"], d["s8"], d["q4"], d["y_2cls"], d["xy"], "fp32"))

                                    if emp_r_list:
                                        exp3_axis_log.append({"protocol": proto, "snr_db": snr_db, "space": space, "alpha_x": alpha, "emp_mean_r_noise_plus_drift": round(float(np.mean(emp_r_list)), 4)})
                                    for meth in ("raw", "blind_cal_None", "cal_K8", "cal_K16", "cal_K32"):
                                        ms_l = acc_m[meth]
                                        row = {
                                            "protocol": proto, "projector": pp_name, "snr_db": snr_db, "space": space,
                                            "model": m_lbl, "split": sn, "alpha_x": alpha, "method": meth, "n_mc": N_MC_TEST,
                                            "mean_abs_cos_u": round(float(np.mean(cos_acc[meth])), 4) if meth in cos_acc else float("nan"),
                                            **{k: round(float(np.nanmean([m[k] for m in ms_l])), 5) for k in ms_l[0]},
                                        }
                                        exp3_rows.append(row)

                print(f"  Done proto={proto:13s} P_perp={pp_name:15s} SNR={snr_db:4.0f}dB (elapsed={time.perf_counter()-t_exp2:.1f}s)", flush=True)

    # Save all CSVs
    _write_csv(OUT_DIR / "results" / "exp1_neural_spec_calibration.csv", cal_neural_rows)
    _write_csv(OUT_DIR / "results" / "exp2_all_splits_metrics.csv", exp2_rows)
    _write_csv(OUT_DIR / "results" / "exp2_tinyml_budget_and_quant.csv", budget_rows)
    _write_csv(OUT_DIR / "results" / "exp2_learning_curves.csv", curve_rows)
    _write_csv(OUT_DIR / "results" / "exp3_rank1_cal_frames_check.csv", exp3_rows)

    # Compute exact fp32 -> int8_sim deltas straight from exp2_rows (zero summary drift!)
    quant_deltas = {}
    idx_e2 = {(r["protocol"], r["projector"], r["snr_db"], r["model"], r["split"], r["quant"]): r for r in exp2_rows}
    for m_name in ("CircCNN_shared_H8", "CircCNN_shared_H12", "CircCNN_unshared_cond", "TinyGN_damped10"):
        diffs_all = {"auroc": [], "sec8": [], "pe_r_med": [], "bal2": []}
        diffs_75w = {"auroc": [], "sec8": [], "pe_r_med": [], "bal2": []}
        for key, rq in idx_e2.items():
            if key[3] != m_name or key[5] != "int8_sim":
                continue
            rf = idx_e2.get((key[0], key[1], key[2], key[3], key[4], "fp32"))
            if rf is None:
                continue
            for mk in diffs_all:
                if np.isfinite(rf.get(mk, np.nan)) and np.isfinite(rq.get(mk, np.nan)):
                    dval = abs(float(rq[mk]) - float(rf[mk]))
                    diffs_all[mk].append(dval)
                    if key[2] == 75.0 and key[1] == win_pperp[key[0]]:
                        diffs_75w[mk].append(dval)
        quant_deltas[m_name] = {
            "max_all_rows": {k: (round(max(v), 5) if v else None) for k, v in diffs_all.items()},
            "max_75db_win_pperp": {k: (round(max(v), 5) if v else None) for k, v in diffs_75w.items()},
        }

    summary = {
        "scope_labels": [
            "2D_4LAYER_CEM_HZ_1M",
            "SYNTHETIC_MULTI_ANATOMY_PROXIES",
            "APPROX_DIGITIZED",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
            "PARAMETRIC_MIXING_BRACKET",
            "NEEDS_MANUAL_CITATION_CHECK",
            "ESTIMATED_INT8_BYTES",
            "SIMULATED_INT8_EVAL",
            "DESKTOP_CPU_TIMING_ONLY",
            "PARAMETRIC_PLACEHOLDER_CLOTTED_EPS_R_5000",
        ],
        "seed": SEED,
        "wall_time_data_gen_s": round(t_gen_s, 2),
        "wall_time_pperp_s": round(t_pp_s, 2),
        "wall_time_exp2_exp3_s": round(time.perf_counter() - t_exp2, 2),
        "wall_time_total_s": round(time.perf_counter() - t_start, 2),
        "shared_circcnn_checks": checks,
        "min_test_to_train_lesion_dist_mm": round(min_d * 1e3, 3),
        "r_min_norm_brain": RHO_MIN,
        "r_max_norm_brain": RHO_MAX,
        "n_mc_test": N_MC_TEST,
        "snrs_db": list(SNRS_DB),
        "protocols": list(PROTOCOLS),
        "winning_pperp_M_val": win_pperp,
        "chance_baselines": {"binary_auroc": 0.5, "2class_bal_acc": 0.5, "sector8": 0.125, "quad4": 0.25},
        "shape_counts": {k: len(v) for k, v in fams.items()},
        "split_counts": {name: {"total": len(items), "anom": int(sum(it["is_anom"] for it in items)), "null": int(sum(1 - it["is_anom"] for it in items))} for name, items in split_bundles},
        "baseline_proxy_correlations": bp_corr,
        "quant_deltas_exact_from_csv": quant_deltas,
        "exp3_emp_corr_log": exp3_axis_log,
        "footprint_shared_H8": fp_sh8,
        "footprint_shared_H12": fp_sh12,
        "footprint_unshared_cond_3head": {"est_int8_bytes": unsh_3h_bytes, "macs_worst": unsh_3h_macs, "macs_expected_fpr5": round(unsh_cond_exp_macs, 1)},
    }
    (OUT_DIR / "results" / "stage3d_opsiC_pperp_spec_cal_circcnn_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Opsi C total wall time: {summary['wall_time_total_s']:.1f} s ({summary['wall_time_total_s']/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
