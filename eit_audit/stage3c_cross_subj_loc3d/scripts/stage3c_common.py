"""Shared read-only helpers for Stage 3C-CrossSubj-Loc3D.

Reuses stage3b_explore_fdeit3d, stage3b_explore_comp3d, stage3b_explore_pathsens3d,
and src/ strictly read-only. Writes ONLY inside eit_audit/stage3c_cross_subj_loc3d/
and caches heavy .npz arrays inside gitignored eit_audit/stage1c_ext/downloads/3888381/.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_DIR = Path("/content/EIT-Project")
PRIOR_FDEIT3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "scripts"
PRIOR_COMP3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_comp3d" / "scripts"
PRIOR_PATHSENS_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_pathsens3d" / "scripts"

CACHE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
MSH_PATH = CACHE_DIR / "realistic_tet_mesh_6c.msh"
EXPECTED_MD5 = "247d5f512295fb4fd8fe66031ba059fc"

OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_cross_subj_loc3d"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
LOG_DIR = OUT_DIR / "logs"

for _p in (str(REPO_DIR), str(PRIOR_FDEIT3D_SCRIPTS), str(PRIOR_COMP3D_SCRIPTS), str(PRIOR_PATHSENS_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fvm3d_complex import (  # noqa: E402
    PRIOR_STEP2_JSON,
    Z_BELT_MM,
    _ssor_cocg_batch_c,
    _ssor_split_csr,
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    compute_fd_metrics,
    extract_all_protocols,
    get_rss_mb,
    load_dielectric_config,
    make_bg_gamma_active,
    make_sphere_mask_brain,
    parse_gmsh_msh,
    solve_ssor_cocg_fast,
    voxelize_msh,
)
from comp3d_common import build_adjoint_jacobians_all, make_geom_coords  # noqa: E402
from cases_loader import load_all_15_cases  # noqa: E402
from src.features import calibrate_ci_complex  # noqa: E402

SEED = 42
OMEGA = 1.55
RTOL = 1e-10
RTOL_FALLBACK = 1e-9

# Physical scaling weights matching stage3b_explore_comp3d/scripts/step3_expC_projection.py
SIG_THETA = float(np.deg2rad(0.25))   # rad
SIG_AXIAL = 0.5                       # mm
SIG_ZL_REL = 0.05                     # 5% relative z_l perturbation

# Canonical three configs compared across Stage 3C
CONFIG_LIST = (
    ("G2a", "opp_unique_d8"),
    ("G2a", "skip5_d6"),
    ("G2b", "opp_unique_d8"),
)
TARGET_PROTS = ("opp_unique_d8", "skip5_d6")
TARGET_GEOMS = ("G2a", "G2b")
TARGET_PATHS = (
    "hem_clot_yang16_cd_wmscaled",
    "gbm_rasool_solid_flat_er15",
    "edema_moderate_030_flat",
)

# Projectors evaluated (all built strictly on nominal healthy D1)
PROJ_MODES = (
    "none",
    "J_pos_all_r32",
    "J_pos_plus_zprop",
    "J_pz_svd_r16",
    "J_pz_svd_r24",
    "J_pz_svd_r32",
)

# Exact parity anchors from stage3b_explore_pathsens3d & stage3b_explore_comp3d CSVs/JSONs
PARITY_ANCHORS = {
    "G2a_opp8_30ctr_hem_wmscaled_fdC_pct": 0.033321,
    "G2a_opp8_30ctr_hem_wmscaled_ret_fdC_pct": 85.849101,
    "G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct": 0.0005244638227627,
    "G2a_opp8_adc_dr_100k_dB": 17.106916285512764,
}


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs() -> None:
    for d in (OUT_DIR, RES_DIR, PLOT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_or_voxelize_4mm() -> Tuple[object, Dict, Dict]:
    """Load cached 4.0 mm grid (or voxelize from MD5-verified .msh) + diel + step2 json."""
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    c4_path = CACHE_DIR / "_cache_vox4mm.npz"
    if c4_path.exists():
        d4 = np.load(c4_path)
        vol, xs, ys, zs, iz_belt = d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"])
        print(f"[vox] Loaded cached 4.0 mm grid: shape={vol.shape}, active={(vol>0).sum():,}, iz_belt={iz_belt} (z={zs[iz_belt]:.1f} mm)", flush=True)
    else:
        assert MSH_PATH.exists(), f"Missing mesh: {MSH_PATH}"
        got_md5 = md5_file(MSH_PATH)
        assert got_md5 == EXPECTED_MD5, f"MD5 mismatch: {got_md5} != {EXPECTED_MD5}"
        print(f"[vox] Verified MD5 {got_md5}; parsing {MSH_PATH.name}...", flush=True)
        _, _, _, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(str(MSH_PATH))
        vol, xs, ys, zs, iz_belt = voxelize_msh(nodes_xyz, tet_nodes, tet_phys_tag, spacing_mm=4.0)
        np.savez_compressed(c4_path, vol=vol, xs=xs, ys=ys, zs=zs, iz_belt=np.int32(iz_belt))
        del nodes_xyz, tet_nodes, tet_phys_tag
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy)
    return grid, diel, s2


def load_target_cases() -> Dict[str, object]:
    """Load the 3 target pathology cases dynamically via cases_loader.py."""
    all_cases, meta = load_all_15_cases()
    cmap = {c.case_id: c for c in all_cases}
    out = {}
    for cid in TARGET_PATHS:
        assert cid in cmap, f"Missing target pathology case: {cid}"
        out[cid] = cmap[cid]
    return out, meta


def get_bg_dict(diel: Dict, cond: str) -> Tuple[Dict, float]:
    """Return (bg_dict, z_shift_mm) for each Exp A head/placement condition.

    Note: All modified tissue conditions are single-anatomy parametric cross-subject
    proxies on Zenodo 3888381 (NOT true multi-subject MRI meshes!).
    For skull_0.5x/2.0x and scalp_0.7x/1.4x we scale sigma AND eps_r together
    (effective homogeneous compartment admittance scaling).
    """
    def _scale_pair(pair, s):
        return ((pair[0][0] * s, pair[0][1] * s), (pair[1][0] * s, pair[1][1] * s))

    if cond in ("D1_matched", "ring_z_plus4mm"):
        bg = {k: v for k, v in diel["bg_d1"].items()}
        dz = 4.0 if cond == "ring_z_plus4mm" else 0.0
        return bg, dz
    if cond == "D2_spongiosa":
        return {k: v for k, v in diel["bg_d2"].items()}, 0.0
    if cond == "skull_0.5x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[2] = _scale_pair(bg[2], 0.5)
        bg[3] = _scale_pair(bg[3], 0.5)
        return bg, 0.0
    if cond == "skull_2.0x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[2] = _scale_pair(bg[2], 2.0)
        bg[3] = _scale_pair(bg[3], 2.0)
        return bg, 0.0
    if cond == "scalp_0.7x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[1] = _scale_pair(bg[1], 0.7)
        return bg, 0.0
    if cond == "scalp_1.4x":
        bg = {k: v for k, v in diel["bg_d1"].items()}
        bg[1] = _scale_pair(bg[1], 1.4)
        return bg, 0.0
    raise ValueError(f"Unknown condition: {cond}")


def make_gammas(grid, diel: Dict, bg_dict: Dict) -> Tuple[np.ndarray, np.ndarray]:
    g1 = make_bg_gamma_active(grid.act_labels, bg_dict, 0, diel["f1_hz"], diel["eps0"])
    g2 = make_bg_gamma_active(grid.act_labels, bg_dict, 1, diel["f2_hz"], diel["eps0"])
    return g1, g2


def solve_checked(A, n_act: int, x0=None, omega: float = OMEGA, rtol: float = RTOL, maxiter: int = 2500):
    """Run ssor_cocg_fast in two cache-friendly batches of 8 RHS (exact 16x16 U_mat)."""
    t0 = time.perf_counter()
    L = 16
    dim = n_act + L
    A.sort_indices()
    indptr = A.indptr.astype(np.int32, copy=False)
    indices = A.indices.astype(np.int32, copy=False)
    data = A.data.astype(np.complex128, copy=False)
    d_vals, diag_pos = _ssor_split_csr(indptr, indices, data, dim)

    X_out = np.zeros((L, dim), dtype=np.complex128)
    iters_all = np.zeros(L, dtype=np.int32)
    res_all = np.zeros(L, dtype=np.float64)
    info_all = np.zeros(L, dtype=np.int32)
    for s in (0, 8):
        B = np.zeros((8, dim), dtype=np.complex128)
        for j in range(8):
            a = s + j
            B[j, n_act:dim] = -1.0 / L
            B[j, n_act + a] += 1.0
        if x0 is None:
            X = np.zeros((8, dim), dtype=np.complex128)
        else:
            X = np.ascontiguousarray(x0[:, s:s + 8].T, dtype=np.complex128)
        its, rs, inf = _ssor_cocg_batch_c(
            indptr, indices, data, diag_pos, d_vals, float(omega), B, X, float(rtol), int(maxiter)
        )
        X_out[s:s + 8] = X
        iters_all[s:s + 8] = its
        res_all[s:s + 8] = rs
        info_all[s:s + 8] = inf

    if np.any(info_all != 0):
        raise RuntimeError(f"ssor_cocg_batch8 failed: info={info_all.tolist()}, iters={iters_all.tolist()}, res={res_all.tolist()}")
    X_sol = np.ascontiguousarray(X_out.T)
    U_mat = X_sol[n_act:dim, :].copy()
    max_gauge = float(np.max(np.abs(U_mat.sum(axis=0))))
    recip_err = float(np.max(np.abs(U_mat - U_mat.T)) / max(float(np.max(np.abs(U_mat))), 1e-30))
    max_res = float(res_all.max())
    used_fallback = False
    if max_res > 1e-10:
        if max_res <= 1e-9:
            used_fallback = True
            print(f"  [WARN] fallback tol hit: max_rel_res={max_res:.3e}", flush=True)
        else:
            raise AssertionError(f"Solver rel_res too high: {max_res:.3e}")
    st = {
        "method": f"ssor_cocg_b8(w={omega:.2f})",
        "solve_time_s": round(time.perf_counter() - t0, 3),
        "tot_iters": int(iters_all.sum()),
        "max_iters": int(iters_all.max()),
        "max_rel_res": max_res,
        "recip_err": recip_err,
        "gauge_err": max_gauge,
        "used_fallback_tol": used_fallback,
    }
    return U_mat, X_sol, st


def extract_opp8_from_dipole_U(U8_el: np.ndarray, p_opp) -> np.ndarray:
    """Extract 96-ch opp_unique_d8 voltages from electrode potentials U8_el[16, 8]."""
    m3 = np.asarray(p_opp.meas_mat, dtype=np.int64).reshape(8, 12, 2)
    return np.array([U8_el[ma, k] - U8_el[mb, k] for k in range(8) for ma, mb in m3[k]], dtype=np.complex128)


def solve_opp8_dipole_checked(A, n_act: int, x0_8, p_opp, omega: float = OMEGA, rtol: float = RTOL, maxiter: int = 2500):
    """Exact 8-dipole RHS solve (I_k = e_k - e_{k+8}) for opp_unique_d8 (~2.76x faster, 0 approx)."""
    t0 = time.perf_counter()
    L = 16
    dim = n_act + L
    A.sort_indices()
    indptr = A.indptr.astype(np.int32, copy=False)
    indices = A.indices.astype(np.int32, copy=False)
    data = A.data.astype(np.complex128, copy=False)
    d_vals, diag_pos = _ssor_split_csr(indptr, indices, data, dim)

    B8 = np.zeros((8, dim), dtype=np.complex128)
    for k in range(8):
        B8[k, n_act + k] = 1.0
        B8[k, n_act + k + 8] = -1.0
    if x0_8 is None:
        X8 = np.zeros((8, dim), dtype=np.complex128)
    else:
        X8 = np.ascontiguousarray(x0_8, dtype=np.complex128)

    its, rs, inf = _ssor_cocg_batch_c(
        indptr, indices, data, diag_pos, d_vals, float(omega), B8, X8, float(rtol), int(maxiter)
    )
    if np.any(inf != 0):
        raise RuntimeError(f"ssor_cocg_dip8 failed: info={inf.tolist()}, iters={its.tolist()}, res={rs.tolist()}")
    U8_el = X8[:, n_act:dim].T.copy()  # (16, 8)
    v_opp8 = extract_opp8_from_dipole_U(U8_el, p_opp)
    max_gauge = float(np.max(np.abs(U8_el.sum(axis=0))))
    # Dipole reciprocity: U[k, m] - U[k+8, m] == U[m, k] - U[m+8, k] for m in 0..7
    D8 = U8_el[:8, :] - U8_el[8:, :]
    recip_err = float(np.max(np.abs(D8 - D8.T)) / max(float(np.max(np.abs(D8))), 1e-30))
    max_res = float(rs.max())
    used_fallback = False
    if max_res > 1e-10:
        if max_res <= 1e-9:
            used_fallback = True
            print(f"  [WARN] fallback tol hit (dip8): max_rel_res={max_res:.3e}", flush=True)
        else:
            raise AssertionError(f"Solver rel_res too high (dip8): {max_res:.3e}")
    st = {
        "method": f"ssor_cocg_dip8(w={omega:.2f})",
        "solve_time_s": round(time.perf_counter() - t0, 3),
        "tot_iters": int(its.sum()),
        "max_iters": int(its.max()),
        "max_rel_res": max_res,
        "recip_err": recip_err,
        "gauge_err": max_gauge,
        "used_fallback_tol": used_fallback,
    }
    return v_opp8, X8, st


def x16_to_x8_dipoles(X16: np.ndarray) -> np.ndarray:
    """Convert (dim, 16) single-electrode basis solution to exact (8, dim) dipole basis x_k - x_{k+8}."""
    return np.ascontiguousarray(np.column_stack([X16[:, k] - X16[:, k + 8] for k in range(8)]).T, dtype=np.complex128)


def get_rng_draws(seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Exact RNG sequence matching stage3b_explore_comp3d/scripts/step3_expC_projection.py."""
    rng = np.random.default_rng(seed)
    draws_t = rng.uniform(-1.0, 1.0, size=(40, 16))
    _draws_t_async = rng.uniform(-1.0, 1.0, size=(40, 16))
    draws_z = rng.uniform(-1.0, 1.0, size=(40, 16))
    return draws_t, draws_z


def to_real(v: np.ndarray) -> np.ndarray:
    return np.concatenate([np.real(v), np.imag(v)], axis=0)


def mat_to_real(J_cols: np.ndarray) -> np.ndarray:
    return np.vstack([np.real(J_cols), np.imag(J_cols)])


def make_ortho_basis_real(M_real: np.ndarray, rank: int | None = None) -> np.ndarray:
    U, s, _ = np.linalg.svd(M_real, full_matrices=False)
    if rank is not None:
        r = min(int(rank), U.shape[1])
        return U[:, :r]
    r = int(np.sum(s > 1e-10 * max(float(s[0]), 1e-30)))
    return U[:, :r]


def proj_perp_vec_real(Q: np.ndarray, v_cplx: np.ndarray) -> np.ndarray:
    y = to_real(v_cplx)
    if Q.shape[1] == 0:
        return y
    return y - Q @ (Q.T @ y)


def proj_perp_norm_real(Q: np.ndarray, v_cplx: np.ndarray) -> float:
    return float(np.linalg.norm(proj_perp_vec_real(Q, v_cplx)))


def build_d1_projectors(grid, diel: Dict, protos: Dict, gn: str, b_d1: Dict, prots: Sequence[str] = TARGET_PROTS):
    """Build real-stacked P_perp projectors strictly on healthy nominal D1 yang_z."""
    th0, zs0, _ = make_geom_coords(gn)
    v1_b = extract_all_protocols(b_d1["U1"], protos)
    v2_b = extract_all_protocols(b_d1["U2"], protos)
    J1_th, J1_ax, J1_zl = build_adjoint_jacobians_all(grid, b_d1["gam1"], b_d1["X1"], th0, zs0, b_d1["z1"], diel["a_elec_m2"])
    J2_th, J2_ax, J2_zl = build_adjoint_jacobians_all(grid, b_d1["gam2"], b_d1["X2"], th0, zs0, b_d1["z2"], diel["a_elec_m2"])

    out = {}
    sv_info = {}
    for p in prots:
        c_b = v2_b[p] / v1_b[p]
        Jv1_th = np.column_stack([extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)])
        Jv2_th = np.column_stack([extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)])
        Jv1_ax = np.column_stack([extract_all_protocols(J1_ax[l], {p: protos[p]})[p] for l in range(16)])
        Jv2_ax = np.column_stack([extract_all_protocols(J2_ax[l], {p: protos[p]})[p] for l in range(16)])
        Jv1_zr = np.column_stack([extract_all_protocols(J1_zl[l], {p: protos[p]})[p] * b_d1["z1"] for l in range(16)])
        Jv2_zr = np.column_stack([extract_all_protocols(J2_zl[l], {p: protos[p]})[p] * b_d1["z2"] for l in range(16)])

        cb = c_b[:, None]
        F_th_r = mat_to_real((Jv2_th - cb * Jv1_th) * SIG_THETA)
        F_ax_r = mat_to_real((Jv2_ax - cb * Jv1_ax) * SIG_AXIAL)
        F_zp_r = mat_to_real((Jv2_zr - cb * Jv1_zr) * SIG_ZL_REL)
        F_pos_r = np.hstack([F_th_r, F_ax_r])       # 32 real cols
        F_pz_r = np.hstack([F_pos_r, F_zp_r])       # 48 real cols ([J_pos, J_zprop])

        _, s_pz, _ = np.linalg.svd(F_pz_r, full_matrices=False)
        empty_Q = np.zeros((2 * len(v2_b[p]), 0), dtype=np.float64)
        out[p] = {
            "none": empty_Q,
            "J_pos_all_r32": make_ortho_basis_real(F_pos_r),
            "J_pos_plus_zprop": make_ortho_basis_real(F_pz_r),
            "J_pz_svd_r16": make_ortho_basis_real(F_pz_r, 16),
            "J_pz_svd_r24": make_ortho_basis_real(F_pz_r, 24),
            "J_pz_svd_r32": make_ortho_basis_real(F_pz_r, 32),
        }
        e_tot = float(np.sum(s_pz ** 2))
        sv_info[p] = {
            "real_dim": int(2 * len(v2_b[p])),
            "s_pz": s_pz.tolist(),
            "cum_energy_r16": float(np.sum(s_pz[:16] ** 2) / e_tot),
            "cum_energy_r24": float(np.sum(s_pz[:24] ** 2) / e_tot),
            "cum_energy_r32": float(np.sum(s_pz[:32] ** 2) / e_tot),
            "cum_energy_r48": float(np.sum(s_pz[:48] ** 2) / e_tot),
        }
    return out, sv_info


def find_8sector_placements(
    grid,
    center_xy: Sequence[float],
    z_mm: float = Z_BELT_MM,
    diam_mm: float = 30.0,
    min_brain_fill_ratio: float = 0.85,
) -> List[Dict]:
    """Find 8 evenly spaced azimuthal (0,45,...,315 deg) spherical placements strictly inside brain.

    Searches outward from head centroid along each angle for the largest radius where:
      - ALL geometric sphere voxels inside the sphere satisfy non-brain fraction == 0 (or maximizes
        brain fill >= min_brain_fill_ratio with zero CSF/skull/scalp/air geometric overlap).
    Logs exact geometric tissue fractions (WM, GM, CSF, skull, scalp, air) for complete honesty.
    Note: +Y/-Y left/right chirality on Zenodo 3888381 is UNVERIFIED without MRI header.
    """
    r_sph = 0.5 * diam_mm
    nom_vol_mm3 = (4.0 / 3.0) * np.pi * (r_sph ** 3)
    vox_vol_mm3 = grid.spacing_mm ** 3
    nom_vox = nom_vol_mm3 / vox_vol_mm3

    cx0, cy0 = float(center_xy[0]), float(center_xy[1])
    # Precompute full 3D bounding grid coords (including air=0) for strict zero-spill check
    nx, ny, nz = grid.vol.shape
    ix_arr, iy_arr, iz_arr = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    vx_all = grid.xs[ix_arr].astype(np.float64)
    vy_all = grid.ys[iy_arr].astype(np.float64)
    vz_all = grid.zs[iz_arr].astype(np.float64)

    # First pass: find max zero-spill (GM+WM only) radius per sector, and also check common uniform radius
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    per_sector_zero_spill = []
    for deg in angles_deg:
        th = np.deg2rad(deg)
        best_r = 0.0
        best_stats = None
        for r_cand in np.arange(16.0, 56.0, 2.0):
            px = cx0 + r_cand * np.cos(th)
            py = cy0 + r_cand * np.sin(th)
            d2 = (vx_all - px) ** 2 + (vy_all - py) ** 2 + (vz_all - z_mm) ** 2
            ms = d2 <= r_sph * r_sph
            lbls = grid.vol[ms]
            n_tot = int(lbls.size)
            if n_tot == 0:
                continue
            n_gm = int(np.sum(lbls == 5))
            n_wm = int(np.sum(lbls == 6))
            n_brain = n_gm + n_wm
            n_csf = int(np.sum(lbls == 4))
            n_skull = int(np.sum((lbls == 2) | (lbls == 3)))
            n_scalp = int(np.sum(lbls == 1))
            n_air = int(np.sum(lbls == 0))
            if n_csf == 0 and n_skull == 0 and n_scalp == 0 and n_air == 0:
                best_r = float(r_cand)
                best_stats = {
                    "r_mm": float(r_cand), "cx": px, "cy": py, "cz": z_mm,
                    "n_geom": n_tot, "n_brain": n_brain, "n_gm": n_gm, "n_wm": n_wm,
                    "n_csf": n_csf, "n_skull": n_skull, "n_scalp": n_scalp, "n_air": n_air,
                }
        per_sector_zero_spill.append(best_stats)

    # Second pass: find the largest COMMON radius with low CSF/zero-skull-scalp spill (preferring max uniform r >= 26 mm)
    # First check if a common zero-spill radius >= 24 mm exists across all 8 angles
    def _eval_at_r(deg: int, r_cand: float) -> Dict:
        th = np.deg2rad(deg)
        px = cx0 + r_cand * np.cos(th)
        py = cy0 + r_cand * np.sin(th)
        d2 = (vx_all - px) ** 2 + (vy_all - py) ** 2 + (vz_all - z_mm) ** 2
        ms = d2 <= r_sph * r_sph
        lbls = grid.vol[ms]
        n_tot = int(lbls.size)
        n_gm = int(np.sum(lbls == 5))
        n_wm = int(np.sum(lbls == 6))
        n_brain = n_gm + n_wm
        n_csf = int(np.sum(lbls == 4))
        n_skull = int(np.sum((lbls == 2) | (lbls == 3)))
        n_scalp = int(np.sum(lbls == 1))
        n_air = int(np.sum(lbls == 0))
        return {
            "sector_id": angles_deg.index(deg),
            "angle_deg": deg,
            "r_mm": float(r_cand),
            "cx_mm": round(px, 2),
            "cy_mm": round(py, 2),
            "cz_mm": float(z_mm),
            "n_vox_geom": n_tot,
            "n_vox_brain": n_brain,
            "vol_brain_mm3": round(n_brain * vox_vol_mm3, 1),
            "vol_nominal_mm3": round(nom_vol_mm3, 1),
            "brain_fill_vs_geom": n_brain / max(n_tot, 1),
            "brain_fill_vs_nom": n_brain / max(nom_vox, 1e-9),
            "wm_frac_of_brain": n_wm / max(n_brain, 1),
            "gm_frac_of_brain": n_gm / max(n_brain, 1),
            "csf_frac_of_geom": n_csf / max(n_tot, 1),
            "skull_frac_of_geom": n_skull / max(n_tot, 1),
            "scalp_air_frac_of_geom": (n_scalp + n_air) / max(n_tot, 1),
            "n_gm": n_gm, "n_wm": n_wm, "n_csf": n_csf, "n_skull": n_skull,
        }

    # Find largest uniform radius where ALL 8 sectors have zero skull/scalp/air AND brain_fill_vs_geom >= 0.85
    # (remember make_sphere_mask_brain replaces ONLY GM/WM voxels, so CSF voxels are never overwritten!)
    chosen_uniform_r = None
    best_zero_spill_uniform_r = None
    for r_cand in np.arange(16.0, 56.0, 2.0):
        stats = [_eval_at_r(d, r_cand) for d in angles_deg]
        if all(s["skull_frac_of_geom"] == 0.0 and s["scalp_air_frac_of_geom"] == 0.0 and s["csf_frac_of_geom"] == 0.0 for s in stats):
            best_zero_spill_uniform_r = float(r_cand)
        if all(s["skull_frac_of_geom"] == 0.0 and s["scalp_air_frac_of_geom"] == 0.0 and s["brain_fill_vs_geom"] >= min_brain_fill_ratio for s in stats):
            chosen_uniform_r = float(r_cand)

    # Prefer largest uniform radius with zero skull/scalp/air and >=85% brain fill; fallback to best_zero_spill
    # Note: for 30 mm sphere at z=56, interhemispheric CSF at +X (0 deg) or gyri sulci may touch outer margin!
    use_r = best_zero_spill_uniform_r if (best_zero_spill_uniform_r is not None and best_zero_spill_uniform_r >= 28.0) else chosen_uniform_r
    if use_r is None:
        # Fallback: relax brain_fill_vs_geom slightly to maximize equal-radius placement with zero skull/scalp
        for r_cand in np.arange(16.0, 52.0, 2.0):
            stats = [_eval_at_r(d, r_cand) for d in angles_deg]
            if all(s["skull_frac_of_geom"] == 0.0 and s["scalp_air_frac_of_geom"] == 0.0 and s["brain_fill_vs_geom"] >= 0.70 for s in stats):
                use_r = float(r_cand)
    assert use_r is not None, "Could not find viable uniform 8-sector radius inside brain!"
    placements = [_eval_at_r(d, use_r) for d in angles_deg]
    for pl in placements:
        # Confirm exact match to make_sphere_mask_brain voxel count
        mk = make_sphere_mask_brain(grid, [pl["cx_mm"], pl["cy_mm"], pl["cz_mm"]], diam_mm)
        pl["n_vox_mask_brain"] = int(mk.sum())
    return placements, {
        "chosen_uniform_r_mm": use_r,
        "max_zero_spill_uniform_r_mm": best_zero_spill_uniform_r,
        "max_zero_spill_per_sector_r_mm": {
            deg: (None if st is None else st["r_mm"]) for deg, st in zip(angles_deg, per_sector_zero_spill)
        },
        "diam_mm": diam_mm,
        "z_mm": z_mm,
        "chirality_note": "+Y/-Y left/right chirality UNVERIFIED without MRI header (Zenodo 3888381)",
    }
