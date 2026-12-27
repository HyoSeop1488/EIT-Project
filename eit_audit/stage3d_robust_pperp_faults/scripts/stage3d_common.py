"""Shared read-only helpers for Stage 3D-Robust-Pperp-Faults.

Strictly reuses stage3b_explore_fdeit3d, stage3b_explore_comp3d,
stage3b_explore_pathsens3d, stage3c_cross_subj_loc3d, stage3c_loc_stress,
and src/ read-only. Writes outputs ONLY inside eit_audit/stage3d_robust_pperp_faults/
and caches heavy .npz arrays inside gitignored eit_audit/stage1c_ext/downloads/3888381/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_DIR = Path("/content/EIT-Project")
PRIOR_STRESS_SCRIPTS = REPO_DIR / "eit_audit" / "stage3c_loc_stress" / "scripts"
if str(PRIOR_STRESS_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PRIOR_STRESS_SCRIPTS))

import loc_stress_common as lsc  # noqa: E402
sc = lsc.sc

OUT_DIR = REPO_DIR / "eit_audit" / "stage3d_robust_pperp_faults"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
LOG_DIR = OUT_DIR / "logs"

CACHE_DIR = sc.CACHE_DIR
PRIOR_BASE_CACHE = lsc.PRIOR_BASE_CACHE
PRIOR_PERT_CACHE = lsc.PRIOR_PERT_CACHE
PRIOR_CTR_CACHE = lsc.PRIOR_CTR_CACHE
PRIOR_EXTRA_PERT_CACHE = lsc.NEW_PERT_CACHE
PRIOR_TEST_CACHE = lsc.NEW_TEST_CACHE
PRIOR_TEST_META_CSV = lsc.RES_DIR / "expB_test_lesions_meta.csv"

NEW_CACHE = CACHE_DIR / "_cache_stage3d_robust.npz"

SEED = sc.SEED
OMEGA = sc.OMEGA
RTOL = sc.RTOL
RTOL_FALLBACK = sc.RTOL_FALLBACK
GEOM = "G2a"
PROTS = ("opp_unique_d8", "skip5_d6")
TARGET_PATHS = sc.TARGET_PATHS

SIG_THETA = sc.SIG_THETA
SIG_AXIAL = sc.SIG_AXIAL
SIG_ZL_REL = sc.SIG_ZL_REL


def ensure_dirs() -> None:
    for d in (OUT_DIR, RES_DIR, PLOT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def get_bg_dict_ext(diel: Dict, cond: str) -> Tuple[Dict, float]:
    """Extended head/placement condition registry on Zenodo 3888381.

    Single-anatomy parametric cross-subject proxies (NOT true multi-subject MRIs).
    """
    def _scale_pair(pair, s):
        return ((pair[0][0] * s, pair[0][1] * s), (pair[1][0] * s, pair[1][1] * s))

    if cond == "ring_z_minus4mm":
        return {k: v for k, v in diel["bg_d1"].items()}, -4.0
    if cond == "ring_z_plus2mm":
        return {k: v for k, v in diel["bg_d1"].items()}, 2.0
    if cond == "skull_0.6x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[2] = _scale_pair(bg[2], 0.6)
        bg[3] = _scale_pair(bg[3], 0.6)
        return bg, 0.0
    if cond == "skull_1.7x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[2] = _scale_pair(bg[2], 1.7)
        bg[3] = _scale_pair(bg[3], 1.7)
        return bg, 0.0
    return sc.get_bg_dict(diel, cond)


def build_nuisance_matrix_real(
    grid,
    diel: Dict,
    protos: Dict,
    gn: str,
    base: Dict,
    prot: str,
    z_shift_mm: float = 0.0,
) -> np.ndarray:
    """Build real-stacked 48-col nuisance Jacobian matrix [F_th, F_ax, F_zp] at a given baseline."""
    th0, zs0, _ = sc.make_geom_coords(gn)
    zs = zs0 + z_shift_mm
    v1_b = sc.extract_all_protocols(base["U1"], {prot: protos[prot]})[prot]
    v2_b = sc.extract_all_protocols(base["U2"], {prot: protos[prot]})[prot]
    c_b = (v2_b / v1_b)[:, None]
    J1_th, J1_ax, J1_zl = sc.build_adjoint_jacobians_all(
        grid, base["gam1"], base["X1"], th0, zs, base["z1"], diel["a_elec_m2"]
    )
    J2_th, J2_ax, J2_zl = sc.build_adjoint_jacobians_all(
        grid, base["gam2"], base["X2"], th0, zs, base["z2"], diel["a_elec_m2"]
    )
    Jv1_th = np.column_stack([sc.extract_all_protocols(J1_th[l], {prot: protos[prot]})[prot] for l in range(16)])
    Jv2_th = np.column_stack([sc.extract_all_protocols(J2_th[l], {prot: protos[prot]})[prot] for l in range(16)])
    Jv1_ax = np.column_stack([sc.extract_all_protocols(J1_ax[l], {prot: protos[prot]})[prot] for l in range(16)])
    Jv2_ax = np.column_stack([sc.extract_all_protocols(J2_ax[l], {prot: protos[prot]})[prot] for l in range(16)])
    Jv1_zr = np.column_stack([sc.extract_all_protocols(J1_zl[l], {prot: protos[prot]})[prot] * base["z1"] for l in range(16)])
    Jv2_zr = np.column_stack([sc.extract_all_protocols(J2_zl[l], {prot: protos[prot]})[prot] * base["z2"] for l in range(16)])
    F_th_r = sc.mat_to_real((Jv2_th - c_b * Jv1_th) * SIG_THETA)
    F_ax_r = sc.mat_to_real((Jv2_ax - c_b * Jv1_ax) * SIG_AXIAL)
    F_zp_r = sc.mat_to_real((Jv2_zr - c_b * Jv1_zr) * SIG_ZL_REL)
    return np.hstack([F_th_r, F_ax_r, F_zp_r])


def build_raw_jacobians_for_cond(grid, diel: Dict, gn: str, base: Dict, z_shift_mm: float = 0.0):
    """Return (J1_th, J1_ax, J1_zl, J2_th, J2_ax, J2_zl) for a baseline dict."""
    th0, zs0, _ = sc.make_geom_coords(gn)
    zs = zs0 + z_shift_mm
    J1_th, J1_ax, J1_zl = sc.build_adjoint_jacobians_all(
        grid, base["gam1"], base["X1"], th0, zs, base["z1"], diel["a_elec_m2"]
    )
    J2_th, J2_ax, J2_zl = sc.build_adjoint_jacobians_all(
        grid, base["gam2"], base["X2"], th0, zs, base["z2"], diel["a_elec_m2"]
    )
    return J1_th, J1_ax, J1_zl, J2_th, J2_ax, J2_zl


def make_F_pz_from_jacs(jacs, base: Dict, protos: Dict, prot: str, ch_mask: np.ndarray | None = None) -> np.ndarray:
    """Assemble real-stacked [F_th, F_ax, F_zp], optionally restricted to surviving channels ch_mask."""
    J1_th, J1_ax, J1_zl, J2_th, J2_ax, J2_zl = jacs
    v1_b = sc.extract_all_protocols(base["U1"], {prot: protos[prot]})[prot]
    v2_b = sc.extract_all_protocols(base["U2"], {prot: protos[prot]})[prot]
    if ch_mask is not None:
        v1_b = v1_b[ch_mask]
        v2_b = v2_b[ch_mask]
    c_b = (v2_b / v1_b)[:, None]

    def _cols(Jlist, scale=1.0):
        M = np.column_stack([sc.extract_all_protocols(Jlist[l], {prot: protos[prot]})[prot] * scale for l in range(16)])
        return M[ch_mask, :] if ch_mask is not None else M

    F_th_r = sc.mat_to_real((_cols(J2_th) - c_b * _cols(J1_th)) * SIG_THETA)
    F_ax_r = sc.mat_to_real((_cols(J2_ax) - c_b * _cols(J1_ax)) * SIG_AXIAL)
    F_zp_r = sc.mat_to_real((_cols(J2_zl, base["z2"]) - c_b * _cols(J1_zl, base["z1"])) * SIG_ZL_REL)
    return np.hstack([F_th_r, F_ax_r, F_zp_r])


def tune_soft_lambda(s_vals: np.ndarray, target_supp_frac: float) -> Tuple[float, float, float]:
    """Find largest lambda (smallest eff_rank) such that analytical nuisance suppression >= target_supp_frac."""
    s2 = s_vals ** 2
    e_tot = float(np.sum(s2))
    s_max = float(s_vals[0])
    grid = np.logspace(-5, np.log10(2.0), 4000) * s_max
    best = (float(grid[0]), float(grid[0] / s_max), lsc.soft_effective_rank(s_vals, float(grid[0])))
    for lam in grid:
        res_frac = (lam ** 2) / (s2 + lam ** 2)
        e_res = float(np.sum((res_frac ** 2) * s2))
        supp = 1.0 - e_res / max(e_tot, 1e-30)
        if supp >= target_supp_frac:
            best = (float(lam), float(lam / s_max), lsc.soft_effective_rank(s_vals, float(lam)))
    return best


def apply_projector_spec(spec: Tuple, v_cplx: np.ndarray) -> np.ndarray:
    """Apply ('hard', Q) or ('soft', U, s, lam) projector to complex vector v_cplx."""
    kind = spec[0]
    y = sc.to_real(v_cplx)
    if kind == "hard":
        Q = spec[1]
        return y if Q.shape[1] == 0 else y - Q @ (Q.T @ y)
    if kind == "soft":
        _, U, s, lam = spec
        return lsc.apply_soft_pperp(U, s, lam, y)
    raise ValueError(f"Unknown projector kind: {kind}")


def touching_mask_from_src(protos_dict: Dict, pname: str, bad_el: int = 0) -> np.ndarray:
    """Dynamic boolean mask of surviving channels that do NOT touch bad_el."""
    keeps = []
    for p in protos_dict[pname]:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        meas_3d = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_meas = meas_3d.shape[1]
        ex_rep = np.repeat(ex, n_meas, axis=0)
        m_flat = meas_3d.reshape(-1, 2)
        bad = (
            (ex_rep[:, 0] == bad_el)
            | (ex_rep[:, 1] == bad_el)
            | (m_flat[:, 0] == bad_el)
            | (m_flat[:, 1] == bad_el)
        )
        keeps.append(~bad)
    return np.concatenate(keeps)


def load_cache_dict(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    return dict(np.load(path))


def save_cache_dict(path: Path, data: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)


def load_base_dict(store: Dict[str, np.ndarray], grid, diel: Dict, cond: str, gn: str = GEOM) -> Dict:
    bg, dz = get_bg_dict_ext(diel, cond)
    g1, g2 = sc.make_gammas(grid, diel, bg)
    return {
        "U1": store[f"{gn}_{cond}_U1"],
        "X1": store[f"{gn}_{cond}_X1"],
        "U2": store[f"{gn}_{cond}_U2"],
        "X2": store[f"{gn}_{cond}_X2"],
        "gam1": g1,
        "gam2": g2,
        "z1": diel["z_yang_10k"],
        "z2": diel["z_yang_100k"],
        "dz": dz,
        "cond": cond,
    }


def make_solver_tracker():
    return {
        "n_solves": 0,
        "n_fallbacks": 0,
        "max_rel_res": 0.0,
        "max_recip": 0.0,
        "max_gauge": 0.0,
        "total_solve_s": 0.0,
    }


def track_stat(tr: Dict, st: Dict) -> None:
    tr["n_solves"] += 1
    if st.get("used_fallback_tol", False):
        tr["n_fallbacks"] += 1
    tr["max_rel_res"] = max(tr["max_rel_res"], float(st["max_rel_res"]))
    tr["max_recip"] = max(tr["max_recip"], float(st["recip_err"]))
    tr["max_gauge"] = max(tr["max_gauge"], float(st["gauge_err"]))
    tr["total_solve_s"] += float(st["solve_time_s"])


def solve_f1_f2_pair(grid, gam1, gam2, patches, z1, z2, x0_1, x0_2, tracker: Dict, rtol: float = RTOL, maxiter: int = 3500):
    A1 = sc.assemble_fvm_cem_complex(grid, gam1, patches, z1)
    U1, X1, st1 = sc.solve_checked(A1, grid.n_act, x0=x0_1, omega=OMEGA, rtol=rtol, maxiter=maxiter)
    track_stat(tracker, st1)
    A2 = sc.assemble_fvm_cem_complex(grid, gam2, patches, z2)
    U2, X2, st2 = sc.solve_checked(A2, grid.n_act, x0=x0_2, omega=OMEGA, rtol=rtol, maxiter=maxiter)
    track_stat(tracker, st2)
    return U1, X1, U2, X2, st1, st2
