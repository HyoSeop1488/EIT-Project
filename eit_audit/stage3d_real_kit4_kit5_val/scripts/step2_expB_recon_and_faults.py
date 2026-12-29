"""Step 2 — Exp B: Real-data reconstruction (Tikhonov, NOSER, TinyGN int8_sim,
Huber_IRLS_GN), promoted src/ surrogate forward cross-check (cem_2d & fvm3d_cem),
drift ablation (rank1_detrend / cm_remove / alpha_real), and e0 fault stress test
on Zenodo 24120439 (KIT4 AgarCylinderPhantom & KIT5 HeadPhantom).

SCOPE & HONESTY LABELS:
  - Shipped exact meshes/Jacobians are tagged `SHIPPED_MESH_EXACT`.
  - Promoted `src/cem_2d.py` & `src/fvm3d_cem.py` proxies are tagged `SURROGATE_TANK_MESH_APPROX`.
  - TinyGN bytes/eval/timings are `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`.
  - e0 fault tests are `SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME`.
  - Cross-domain transfer of 3888381-trained MLP/CircCNN is SKIPPED (`PROTOCOL_OR_GEOMETRY_MISMATCH`).
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import scipy.io
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import ConvexHull, Delaunay

REPO_DIR = pathlib.Path("/content/EIT-Project")
sys.path.insert(0, str(REPO_DIR))

from src.cem_2d import CEMForward, build_disk_mesh, extract_voltages
from src.features import rescale_alpha_real
from src.fvm3d_cem import (
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_smooth_electrodes,
    check_symmetry,
    solve_all_electrodes_fvm3d,
)
from src.protocols import build_protocol_pairs
from src.robust_pperp import (
    build_masked_channel_indices,
    cm_remove,
    rank1_detrend,
)
from src.tinygn import (
    DESKTOP_CPU_TIMING_TAG,
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    build_polar_grid_projector,
    build_weighted_tikh_svd,
    centroid_from_ds,
    compress_projector_svd,
    eval_svd_int8_sim,
    gcv_and_lcurve,
    projector_from_svd,
)

SEED = 42
OUT_DIR = REPO_DIR / "eit_audit/stage3d_real_kit4_kit5_val"
EXT = OUT_DIR / "lit_cache/extracted"
RES_DIR = OUT_DIR / "results"
CACHE_DIR = OUT_DIR / "lit_cache"
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_h5_mat(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        V = np.asarray(f["voltages_matrix"][()], dtype=np.float64)
        I = np.asarray(f["currents_matrix"][()], dtype=np.float64)
    return V, I


def compute_angle_deg(xy: np.ndarray) -> float:
    return float(np.mod(np.degrees(np.arctan2(xy[1], xy[0])), 360.0))


def angle_diff_deg(a: float, b: float) -> float:
    return float(abs((a - b + 180.0) % 360.0 - 180.0))


def angle_to_sec8(deg: float) -> int:
    return int(np.floor((deg % 360.0) / 45.0)) % 8


def angle_to_quad4(deg: float) -> int:
    return int(np.floor((deg % 360.0) / 90.0)) % 4


def greit_metrics(ds: np.ndarray, coords: np.ndarray, ref_xy: np.ndarray, R_norm: float, sign: float = 1.0) -> Dict[str, float]:
    """Compute reference-anchored PE/MAE/Sec8/Quad4 and reference-free RES/AR/SD."""
    s = ds * sign
    mx = float(np.max(s))
    if mx <= 1e-18:
        return dict(pe_mm=np.nan, pe_r=np.nan, mae_deg=np.nan, sec8_ok=0.0, quad4_ok=0.0,
                    res=np.nan, ar=np.nan, sd=np.nan, pred_x=np.nan, pred_y=np.nan, pred_z=np.nan)
    # Peak-weighted centroid above 50% max (consistent with src.tinygn)
    mask = s >= 0.5 * mx
    w = (s[mask] ** 2)
    cen = (w[:, None] * coords[mask]).sum(axis=0) / w.sum()
    # PE in mm (coords in cm -> *10)
    pe_cm = float(np.linalg.norm(cen[:2] - ref_xy[:2]))
    pe_mm = pe_cm * 10.0
    pe_r = pe_cm / R_norm
    ang_p = compute_angle_deg(cen[:2])
    ang_t = compute_angle_deg(ref_xy[:2])
    mae = angle_diff_deg(ang_p, ang_t)
    sec8_ok = float(angle_to_sec8(ang_p) == angle_to_sec8(ang_t))
    quad4_ok = float(angle_to_quad4(ang_p) == angle_to_quad4(ang_t))
    # RES: fraction of image support >= 0.5*max, sqrt -> linear extent (GREIT)
    frac = float(np.mean(mask))
    dim = coords.shape[1]
    res = float(frac ** (1.0 / dim))
    # AR: sum of positive response / max (normalized integral)
    ar = float(np.sum(np.maximum(s, 0.0)) / max(mx, 1e-18)) / len(s)
    # SD: fraction of half-max support outside enclosing disk/sphere centered at cen with equiv radius
    radii = np.linalg.norm(coords[mask] - cen[None, :], axis=1)
    r_eq = float(np.percentile(np.linalg.norm(coords - cen[None, :], axis=1), 100.0 * frac))
    sd = float(np.mean(radii > r_eq)) if mask.sum() > 0 else np.nan
    return dict(
        pe_mm=pe_mm,
        pe_r=pe_r,
        mae_deg=mae,
        sec8_ok=sec8_ok,
        quad4_ok=quad4_ok,
        res=res,
        ar=ar,
        sd=sd,
        pred_x=float(cen[0]),
        pred_y=float(cen[1]),
        pred_z=float(cen[2]) if dim == 3 else 0.0,
    )


def huber_irls_gn_solve(
    J: np.ndarray,
    dv: np.ndarray,
    lam_rel: float,
    p: float = 0.0,
    k_huber: float = 1.345,
    n_iter: int = 15,
    tol: float = 1e-4,
    precomputed_svd: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Robust Huber L1/L2 data-fidelity Gauss-Newton solver (dual Woodbury form for M << N).

    Minimizes sum_i rho_Huber((J @ ds - dv)_i / scale) + lam * ||D^p ds||_2^2
    where lam = lam_rel * trace(J_w J_w^T) / M.
    """
    t0 = time.perf_counter()
    M, N = J.shape
    s_col = np.linalg.norm(J, axis=0)
    s_safe = np.where(s_col > 0.0, s_col, 1.0)
    col_sc = s_safe ** (-float(p))
    Jw = J * col_sc[None, :]
    if precomputed_svd is not None:
        _, sv, _, _, tr_mean = precomputed_svd
    else:
        tr_mean = float(np.sum(Jw * Jw) / M)
    lam = float(lam_rel) * tr_mean

    # Start with standard L2 Tikhonov
    JJt = Jw @ Jw.T
    alpha_dual = np.linalg.solve(JJt + lam * np.eye(M), dv)
    ds_w = Jw.T @ alpha_dual
    w = np.ones(M, dtype=np.float64)
    norm_floor = 1e-6 * float(np.linalg.norm(dv)) / np.sqrt(max(M, 1))

    for _ in range(n_iter):
        r = dv - Jw @ ds_w
        mad = float(np.median(np.abs(r)))
        scale = max(1.4826 * mad, norm_floor, 1e-18)
        delta = k_huber * scale
        abs_r = np.abs(r)
        w_new = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
        # Dual solve with diagonal W = diag(w_new):
        # (Jw^T W Jw + lam I)^{-1} Jw^T W dv = Jw^T W^{1/2} (W^{1/2} Jw Jw^T W^{1/2} + lam I)^{-1} W^{1/2} dv
        sw = np.sqrt(w_new)
        A_w = (sw[:, None] * JJt) * sw[None, :]
        A_w.flat[:: M + 1] += lam
        rhs_w = sw * dv
        y_w = np.linalg.solve(A_w, rhs_w)
        ds_w = Jw.T @ (sw * y_w)
        if float(np.max(np.abs(w_new - w))) < tol:
            w = w_new
            break
        w = w_new

    ds = col_sc * ds_w
    ms = 1e3 * (time.perf_counter() - t0)
    return ds, w, ms


def build_tinygn_projector(
    R_full: np.ndarray,
    coords_xy: np.ndarray,
    r_max: float,
    n_r: int = 6,
    n_th: int = 16,
    rank: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build equal-area polar grid projector P @ R_full (G, M) and SVD rank-k factors."""
    areas = np.ones(coords_xy.shape[0], dtype=np.float64)
    P, xy_g = build_polar_grid_projector(coords_xy, areas, r_brain=r_max, n_r=n_r, n_th=n_th)
    R_g = P @ R_full
    U_f, V_f = compress_projector_svd(R_g, rank=rank)
    return R_g, xy_g, U_f, V_f


def build_kit4_surrogate_cem2d(I_ref: np.ndarray) -> dict:
    """Build promoted src.cem_2d disk surrogate matching KIT4 (r=0.14 m, h_z=0.07 m, +7.03 deg CCW)."""
    t0 = time.perf_counter()
    # Build disk mesh, rotate coordinates by +7.03 deg CCW to match KIT4 el[0] = +7.03 deg!
    mesh = build_disk_mesh(radius=0.14, n_rings=10, n_per_period=8, edges_per_el=2,
                           el_coverage_frac=2.5 / (2.0 * np.pi * 14.0 / 16.0), n_el=16)
    ang_off = np.deg2rad(7.03)
    ca, sa = np.cos(ang_off), np.sin(ang_off)
    rot = np.array([[ca, -sa], [sa, ca]])
    mesh.node = mesh.node @ rot.T
    mesh.tri_centroid = mesh.tri_centroid @ rot.T
    mesh.el_angles_rad = mesh.el_angles_rad + ang_off
    # Update grad_b, grad_c by rotating basis gradients
    gb = mesh.grad_b.copy()
    gc = mesh.grad_c.copy()
    mesh.grad_b = ca * gb - sa * gc
    mesh.grad_c = sa * gb + ca * gc

    fwd = CEMForward(mesh, h_z=0.07)
    sig_bg = np.full(mesh.n_tri, 0.135, dtype=np.float64)  # 1.35 mS/cm = 0.135 S/m
    z_el = 1e-3  # nominal uniform contact impedance [Ohm*m^2]
    A = fwd.assemble(sig_bg, z_el)
    sym_err = check_symmetry(A)
    phi_b, U_b, _ = fwd.solve_basis(sig_bg, z_el)
    recip_err = float(np.max(np.abs(U_b - U_b.T)) / np.max(np.abs(U_b)))

    # Build exact 208-ch adj_d1 Jacobian matching KIT4 row 0..15 bipolar pairs
    pairs_adj = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    # KIT4 I_ref[:16] is 3.0 mA = 0.003 A
    I_amp_A = float(np.mean(np.max(np.abs(I_ref[:16]), axis=1))) * 1e-3
    J_adj = fwd.compute_jacobian(phi_b, pairs_adj) * I_amp_A  # (208, n_tri)
    v_pred_adj = extract_voltages(U_b, pairs_adj) * I_amp_A

    # Also build full 1264-ch single-ended Jacobian via linear combination of basis gradients!
    phi_tri = phi_b[mesh.element]
    gx = np.einsum("ti,til->tl", mesh.grad_b, phi_tri)
    gy = np.einsum("ti,til->tl", mesh.grad_c, phi_tri)
    # Single-ended U[m, inj] = sum_l I[l] * U_b[m, l], dU[m, inj]/ds_k = -(g_ex * g_m) * h_z * area
    n_exc = I_ref.shape[0]
    I_A = I_ref * 1e-3  # (79, 16) in Amperes
    gx_ex = gx @ I_A.T  # (n_tri, 79)
    gy_ex = gy @ I_A.T
    J_full = np.empty((n_exc * 16, mesh.n_tri), dtype=np.float64)
    wt = -(fwd.h_z * mesh.tri_area)
    for r in range(n_exc):
        J_full[r * 16 : (r + 1) * 16, :] = ((gx_ex[:, r : r + 1] * gx + gy_ex[:, r : r + 1] * gy) * wt[:, None]).T
    v_pred_full = (I_A @ U_b.T).reshape(-1)

    return {
        "mesh": mesh,
        "J_adj208": J_adj,
        "J_full1264": J_full,
        "pairs_adj208": pairs_adj,
        "v_pred_adj208": v_pred_adj,
        "v_pred_full1264": v_pred_full,
        "sym_err": sym_err,
        "recip_err": recip_err,
        "build_s": time.perf_counter() - t0,
        "n_nodes": mesh.n_nodes,
        "n_tri": mesh.n_tri,
    }


def build_kit5_surrogate_fvm3d(I_ref: np.ndarray) -> dict:
    """Build coarse 3D FVM-CEM head-tank surrogate using promoted src.fvm3d_cem!

    Voxelizes the convex hull of the shipped KIT5 outer head mesh surface (no interior skull),
    places 32 smooth Gaussian Robin electrodes at the exact shipped coordinates, solves the
    32-el basis with complex-symmetric SSOR-COCG (real sigma_bg = 0.400 S/m, imag=0), and
    computes the exact adjoint Jacobian for the 64x32 = 2,048 KIT5 measurements.
    """
    t0 = time.perf_counter()
    m_fwd = scipy.io.loadmat(EXT / "HeadPhantom/HeadPhantom/Data/mesh_HeadPhantom_3D_forward_41626.mat", simplify_cells=False)["mesh"]
    nodes_cm = m_fwd["nodes"].flat[0]
    els_cell = m_fwd["electrodes"].flat[0]
    el_xyz_mm = np.array([nodes_cm[np.ravel(els_cell.flat[k]).astype(int) - 1].mean(axis=0) * 10.0 for k in range(32)])

    # Coarse 10 mm voxel grid inside shipped mesh convex hull (~2.1k active vox -> very fast & clean!)
    # Check 8 mm too: 13.5 x 19.2 x 11.9 cm = 3080 cm^3; at 8 mm (0.512 cm^3) -> ~3,500 active voxels!
    h_mm = 8.0
    mn = nodes_cm.min(axis=0) * 10.0
    mx = nodes_cm.max(axis=0) * 10.0
    xs = np.arange(mn[0] - h_mm, mx[0] + 1.5 * h_mm, h_mm)
    ys = np.arange(mn[1] - h_mm, mx[1] + 1.5 * h_mm, h_mm)
    zs = np.arange(mn[2] - h_mm, mx[2] + 1.5 * h_mm, h_mm)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    # Shipped surface nodes define the exact boundary; use Delaunay of shipped nodes (fast on surface subsample)
    surf_idx = np.ravel(m_fwd["surfaceNodes"].flat[0]).astype(int) - 1
    surf_mm = nodes_cm[surf_idx] * 10.0
    # Subsample surface for fast ConvexHull/Delaunay containment
    rng = np.random.default_rng(SEED)
    sub = surf_mm[rng.choice(len(surf_mm), size=min(2500, len(surf_mm)), replace=False)]
    # Better: use actual shipped tets bounding box via nearest-surface + convex hull for exact non-convexity tolerance
    hull_dl = Delaunay(sub)
    inside = (hull_dl.find_simplex(pts) >= 0).reshape(len(xs), len(ys), len(zs)).astype(np.int32)
    iz_mid = len(zs) // 2
    grid = build_fvm_grid(inside, xs, ys, zs, iz_belt=iz_mid, center_xy=(0.0, 0.0), z_band_mm=None)

    # Build 32 smooth Gaussian Robin electrodes matching shipped 3D electrode centroids!
    # Note: src.fvm3d_cem.build_smooth_electrodes uses cylindrical (theta, z) which can blend top/bottom near poles,
    # so we construct true 3D Euclidean Gaussian Robin patches on grid.bnd_fx/fy/fz!
    a_elec_m2 = np.pi * (0.005 ** 2)  # radius = 0.5 cm from KIT5HeadTank_DataTracking.pdf
    sig_3d = 6.0  # mm
    bnd_xyz = np.column_stack([grid.bnd_fx, grid.bnd_fy, grid.bnd_fz])
    patches = []
    for k in range(32):
        d2 = np.sum((bnd_xyz - el_xyz_mm[k : k + 1, :]) ** 2, axis=1)
        mk = d2 <= (4.0 * sig_3d) ** 2
        if not np.any(mk):
            mk[int(np.argmin(d2))] = True
        w = np.exp(-0.5 * d2[mk] / (sig_3d ** 2))
        areas = a_elec_m2 * (w / w.sum())
        patches.append((grid.bnd_ci[mk].astype(np.int32), areas.astype(np.float64)))

    gam = np.full(grid.n_act, 0.400 + 0.0j, dtype=np.complex128)  # 4.00 mS/cm = 0.400 S/m
    z_l = 1e-4 + 0.0j  # uniform resistive contact
    A = assemble_fvm_cem_complex(grid, gam, patches, z_l, check_sym=True)
    sym_err = check_symmetry(A)
    U_mat, X_sol, stats = solve_all_electrodes_fvm3d(A, grid.n_act, L=32, omega=1.55, rtol=1e-10, batch_size=8)

    # Build real adjoint sensitivity Jacobian for 64 x 32 = 2,048 KIT5 channels
    i0, i1 = grid.pair_i0, grid.pair_i1
    dx_b = np.real(X_sol[i0, :] - X_sol[i1, :])  # (n_faces, 32)
    I_A = I_ref * 1e-3  # (64, 32) A
    dx_ex = dx_b @ I_A.T  # (n_faces, 64)
    # Exact harmonic derivative dg_face / d(sigma_k) for homogeneous background = 0.5 * h_m on each adjacent cell
    n_faces = len(i0)
    J_vox = np.zeros((64 * 32, grid.n_act), dtype=np.float64)
    w_face = -0.5 * grid.h_m
    for r in range(64):
        # f_sens[f, m] = w_face * dx_ex[f, r] * dx_b[f, m]
        # Accumulate into both incident voxels i0[f] and i1[f]
        contrib = (w_face * dx_ex[:, r : r + 1]) * dx_b  # (n_faces, 32)
        for m in range(32):
            row = r * 32 + m
            np.add.at(J_vox[row], i0, contrib[:, m])
            np.add.at(J_vox[row], i1, contrib[:, m])

    v_pred_full = np.real(I_A @ U_mat.T).reshape(-1)
    return {
        "grid": grid,
        "J_vox": J_vox,
        "coords_cm": grid.act_xyz / 10.0,
        "v_pred_full": v_pred_full,
        "sym_err": sym_err,
        "stats": stats,
        "build_s": time.perf_counter() - t0,
        "n_act": grid.n_act,
        "h_mm": h_mm,
        "el_xyz_mm": el_xyz_mm,
    }


def extract_adj208_from_k4(V: np.ndarray, I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract KIT4 exact 208-ch adj_d1 bipolar voltages matching src.protocols polarity (V_c - V_d)."""
    pairs = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    # Build lookup (a, b) -> row index in KIT4 I[:16]
    ab_to_row = {(int(np.argmax(I[r])), int(np.argmin(I[r]))): r for r in range(16)}
    vals = []
    for a, b, c, d in pairs:
        r = ab_to_row[(int(a), int(b))]
        vals.append(V[r, int(c)] - V[r, int(d)])
    return np.asarray(vals, dtype=np.float64), pairs


def linear_map_full_to_adj208(I: np.ndarray) -> np.ndarray:
    """Return (208, 1264) linear operator mapping KIT4 full single-ended flat vec to src.protocols adj_d1 208-ch."""
    pairs = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
    ab_to_row = {(int(np.argmax(I[r])), int(np.argmin(I[r]))): r for r in range(16)}
    L = np.zeros((len(pairs), 1264), dtype=np.float64)
    for idx, (a, b, c, d) in enumerate(pairs):
        r = ab_to_row[(int(a), int(b))]
        L[idx, r * 16 + int(c)] = 1.0
        L[idx, r * 16 + int(d)] = -1.0
    assert L.shape == (208, 1264)
    return L


def build_single_ended_e0_mask(I: np.ndarray, bad_el: int = 0) -> np.ndarray:
    """Boolean mask (n_exc * n_el,) excluding ALL channels touching bad_el (tx or rx)."""
    n_exc, n_el = I.shape
    mask = np.ones((n_exc, n_el), dtype=bool)
    for r in range(n_exc):
        if abs(I[r, bad_el]) > 1e-6:
            mask[r, :] = False
    mask[:, bad_el] = False
    return mask.reshape(-1)


def main() -> None:
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    lam_grid = np.logspace(-4, 2, 25)

    recon_rows: List[dict] = []
    quant_rows: List[dict] = []
    fault_rows: List[dict] = []

    # ==================================================================
    # PART 1: KIT4 AgarCylinderPhantom (16 el, r=14 cm, 2 inclusions)
    # ==================================================================
    print("=== PART 1: KIT4 AgarCylinderPhantom ===")
    k4_dir = EXT / "AgarCylinderPhantom/AgarCylinderPhantom/Data"
    V4_0, I4_0 = load_h5_mat(k4_dir / "1o0_AgarCylinderPhantom_NoInc.mat")
    V4_1, I4_1 = load_h5_mat(k4_dir / "1o1_AgarCylinderPhantom_2Incs.mat")
    dv4_full = (V4_1 - V4_0).reshape(-1)
    dv4_adj, pairs4_adj = extract_adj208_from_k4(V4_1 - V4_0, I4_0)
    L_adj = linear_map_full_to_adj208(I4_0)

    J4_ship = scipy.io.loadmat(k4_dir / "J_AgarCylinderPhantom.mat")["J"]
    m4_inv = scipy.io.loadmat(k4_dir / "mesh_AgarCylinderPhantom_2D_inverse_1197.mat", simplify_cells=False)["mesh"]
    nodes4 = m4_inv["nodes"].flat[0]  # cm, r=14
    J4_ship_adj = L_adj @ J4_ship

    # Build promoted src.cem_2d surrogate disk (r=0.14 m, h_z=0.07 m, +7.03 deg)
    k4_sur = build_kit4_surrogate_cem2d(I4_0)
    coords4_sur = k4_sur["mesh"].tri_centroid * 100.0  # cm
    print(f"KIT4 src.cem_2d surrogate: nodes={k4_sur['n_nodes']} tris={k4_sur['n_tri']} "
          f"sym_err={k4_sur['sym_err']:.2e} recip_err={k4_sur['recip_err']:.2e} build={k4_sur['build_s']:.2f}s")
    corr_full_pred = float(np.corrcoef(k4_sur["v_pred_full1264"], V4_0.reshape(-1))[0, 1])
    corr_adj_pred = float(np.corrcoef(k4_sur["v_pred_adj208"], extract_adj208_from_k4(V4_0, I4_0)[0])[0, 1])
    print(f"  KIT4 V_ref fit vs src.cem_2d: full1264 r={corr_full_pred:.5f}, adj208 r={corr_adj_pred:.5f}")

    # Evaluate KIT4 with both SHIPPED_MESH_EXACT and SURROGATE_TANK_MESH_APPROX (full1264 & adj208)
    k4_configs = [
        ("SHIPPED_MESH_EXACT", "full_1264", J4_ship, dv4_full, nodes4),
        ("SHIPPED_MESH_EXACT", "adj_d1_208", J4_ship_adj, dv4_adj, nodes4),
        ("SURROGATE_TANK_MESH_APPROX_cem2d", "full_1264", k4_sur["J_full1264"], dv4_full, coords4_sur),
        ("SURROGATE_TANK_MESH_APPROX_cem2d", "adj_d1_208", k4_sur["J_adj208"], dv4_adj, coords4_sur),
    ]

    # Reference anchors = SHIPPED_MESH_EXACT full_1264 Tikhonov L-curve centroids (+small, -large)
    U0, sv0, Vt0, sc0, tr0 = build_weighted_tikh_svd(J4_ship, p=0.0)
    _, lam_l_k4_ref = gcv_and_lcurve(U0, sv0, tr0, dv4_full[None, :], lam_grid)
    R_k4_ref = projector_from_svd(U0, sv0, Vt0, sc0, tr0, lam_l_k4_ref)
    ds_k4_ref = R_k4_ref @ dv4_full
    mp_pos = ds_k4_ref >= 0.5 * ds_k4_ref.max()
    w_pos = ds_k4_ref[mp_pos] ** 2
    ref4_pos = (w_pos[:, None] * nodes4[mp_pos]).sum(axis=0) / w_pos.sum()
    mp_neg = (-ds_k4_ref) >= 0.5 * (-ds_k4_ref).max()
    w_neg = (-ds_k4_ref[mp_neg]) ** 2
    ref4_neg = (w_neg[:, None] * nodes4[mp_neg]).sum(axis=0) / w_neg.sum()
    print(f"KIT4 ref anchors (SHIPPED full_1264 Tikh L-curve lam_rel={lam_l_k4_ref:.3e}): "
          f"+small={ref4_pos.round(2)} cm ({compute_angle_deg(ref4_pos):.1f} deg, SE), "
          f"-large={ref4_neg.round(2)} cm ({compute_angle_deg(ref4_neg):.1f} deg, NW/N)")

    k4_plot_maps = {}
    for mesh_tag, pat_tag, J_use, dv_use, xy_use in k4_configs:
        # 1. Tikhonov (p=0.0, L-curve)
        Ut, svt, Vtt, sct, trt = build_weighted_tikh_svd(J_use, p=0.0)
        gcv_t, lcur_t = gcv_and_lcurve(Ut, svt, trt, dv_use[None, :], lam_grid)
        lam_t = lcur_t
        t0 = time.perf_counter()
        R_t = projector_from_svd(Ut, svt, Vtt, sct, trt, lam_t)
        ds_t = R_t @ dv_use
        ms_t = 1e3 * (time.perf_counter() - t0)

        # 2. NOSER (p=0.50, L-curve)
        Un, svn, Vtn, scn, trn = build_weighted_tikh_svd(J_use, p=0.50)
        gcv_n, lcur_n = gcv_and_lcurve(Un, svn, trn, dv_use[None, :], lam_grid)
        lam_n = lcur_n
        t0 = time.perf_counter()
        R_n = projector_from_svd(Un, svn, Vtn, scn, trn, lam_n)
        ds_n = R_n @ dv_use
        ms_n = 1e3 * (time.perf_counter() - t0)

        # 3. TinyGN_grid96_k12 (fp32 vs int8_sim) — built from NOSER projector (matches Stage 3B TinyGN!)
        R_g, xy_g, U_f, V_f = build_tinygn_projector(R_n, xy_use, r_max=14.0, n_r=6, n_th=16, rank=12)
        t0 = time.perf_counter()
        ds_g_fp32 = U_f @ (V_f @ dv_use)
        ms_g_fp32 = 1e3 * (time.perf_counter() - t0)
        # Positive peak (small) & negative peak (large) int8_sim evaluation
        pred_pos_i8, ms_g_i8, info_i8 = eval_svd_int8_sim(U_f, V_f, dv_use[None, :], xy_g, th=0.50)
        # Note: eval_svd_int8_sim takes |acc| so for signed +/- we also compute signed int8 simulation directly!
        mx_v = np.max(np.abs(V_f), axis=1)
        sV = np.where(mx_v > 0, mx_v / 127.0, 1.0).astype(np.float32)
        Vq = np.clip(np.round(V_f / sV[:, None]), -127, 127).astype(np.int8)
        mx_u = np.max(np.abs(U_f), axis=0)
        sU = np.where(mx_u > 0, mx_u / 127.0, 1.0).astype(np.float32)
        Uq = np.clip(np.round(U_f / sU[None, :]), -127, 127).astype(np.int8)
        dv32 = dv_use.astype(np.float32)
        sA = float(np.max(np.abs(dv32))) / 127.0 if np.max(np.abs(dv32)) > 0 else 1.0
        xq = np.clip(np.round(dv32 / sA), -127, 127).astype(np.int8)
        h_q = (Vq.astype(np.int32) @ xq.astype(np.int32)).astype(np.float32) * (sV * np.float32(sA))
        mx_h = float(np.max(np.abs(h_q * sU)))
        sH = mx_h / 127.0 if mx_h > 0 else 1.0
        hq = np.clip(np.round((h_q * sU) / sH), -127, 127).astype(np.int8)
        ds_g_i8 = ((Uq.astype(np.int32) @ hq.astype(np.int32)).astype(np.float32) * np.float32(sH)).astype(np.float64)

        # 4. Huber_IRLS_GN (using NOSER p=0.50 & lam_n for fair comparison)
        ds_h, w_h, ms_h = huber_irls_gn_solve(J_use, dv_use, lam_rel=lam_n, p=0.50, precomputed_svd=(Un, svn, Vtn, scn, trn))

        for mname, ds_m, crd, lam_u, ms_u in [
            ("Tikhonov_Lcurve", ds_t, xy_use, lam_t, ms_t),
            ("NOSER_p050_Lcurve", ds_n, xy_use, lam_n, ms_n),
            ("TinyGN_grid96_k12_fp32", ds_g_fp32, xy_g, lam_n, ms_g_fp32),
            ("TinyGN_grid96_k12_int8sim", ds_g_i8, xy_g, lam_n, ms_g_i8),
            ("Huber_IRLS_GN_p050", ds_h, xy_use, lam_n, ms_h),
        ]:
            mp_s = greit_metrics(ds_m, crd, ref4_pos, R_norm=14.0, sign=+1.0)
            mn_s = greit_metrics(ds_m, crd, ref4_neg, R_norm=14.0, sign=-1.0)
            for target_lbl, met in [("pos_small_3.05mScm", mp_s), ("neg_large_0.67mScm", mn_s)]:
                recon_rows.append({
                    "tank": "KIT4_AgarCylinder",
                    "mesh_source": mesh_tag,
                    "pattern": pat_tag,
                    "condition": f"1o1_{target_lbl}",
                    "skull": "NoSkull",
                    "method": mname,
                    "lam_rel": lam_u,
                    "tuning_rule": "L-curve (zero coord peeking)",
                    "ref_anchor": "REL_TO_SHIPPED_FULL_TIKH_LCURVE",
                    "cpu_ms_per_frame": ms_u,
                    "timing_scope": DESKTOP_CPU_TIMING_TAG,
                    **met,
                })

        # TinyGN quant delta log
        mp_fp = greit_metrics(ds_g_fp32, xy_g, ref4_pos, R_norm=14.0, sign=+1.0)
        mp_i8 = greit_metrics(ds_g_i8, xy_g, ref4_pos, R_norm=14.0, sign=+1.0)
        mn_fp = greit_metrics(ds_g_fp32, xy_g, ref4_neg, R_norm=14.0, sign=-1.0)
        mn_i8 = greit_metrics(ds_g_i8, xy_g, ref4_neg, R_norm=14.0, sign=-1.0)
        quant_rows.append({
            "tank": "KIT4_AgarCylinder",
            "mesh_source": mesh_tag,
            "pattern": pat_tag,
            "n_ch": int(dv_use.size),
            "grid_G": 96,
            "rank_k": 12,
            "est_int8_bytes": info_i8["total_bytes"],
            "macs_per_frame": info_i8["macs"],
            "byte_scope": ESTIMATED_INT8_BYTES_TAG,
            "eval_scope": SIMULATED_INT8_EVAL_TAG,
            "fp32_pe_mm_pos": mp_fp["pe_mm"],
            "int8_pe_mm_pos": mp_i8["pe_mm"],
            "d_pe_mm_pos": mp_i8["pe_mm"] - mp_fp["pe_mm"],
            "fp32_pe_mm_neg": mn_fp["pe_mm"],
            "int8_pe_mm_neg": mn_i8["pe_mm"],
            "d_pe_mm_neg": mn_i8["pe_mm"] - mn_fp["pe_mm"],
            "cos_ds_fp32_i8": float(np.dot(ds_g_fp32, ds_g_i8) / (np.linalg.norm(ds_g_fp32) * np.linalg.norm(ds_g_i8))),
            "ms_fp32": ms_g_fp32,
            "ms_int8sim": ms_g_i8,
        })

        if mesh_tag == "SHIPPED_MESH_EXACT" and pat_tag == "full_1264":
            k4_plot_maps["shipped_full"] = {
                "nodes": xy_use,
                "xy_g": xy_g,
                "Tikhonov": ds_t,
                "NOSER": ds_n,
                "TinyGN_i8": ds_g_i8,
                "Huber_IRLS": ds_h,
                "ref_pos": ref4_pos,
                "ref_neg": ref4_neg,
            }
        if mesh_tag == "SURROGATE_TANK_MESH_APPROX_cem2d" and pat_tag == "adj_d1_208":
            k4_plot_maps["cem2d_adj208"] = {
                "nodes": xy_use,
                "Tikhonov": ds_t,
                "NOSER": ds_n,
                "ref_pos": ref4_pos,
                "ref_neg": ref4_neg,
            }

    # --- KIT4 e0 fault stress test (both full_1264 and adj_d1_208) ---
    print("\n--- KIT4 e0 fault stress test ---")
    for pat_tag, J_use, dv_clean, mask_e0 in [
        ("full_1264", J4_ship, dv4_full, build_single_ended_e0_mask(I4_0, bad_el=0)),
        ("adj_d1_208", J4_ship_adj, dv4_adj, build_masked_channel_indices("adj_d1", [0], n_el=16, rel_order=False)),
    ]:
        # Inject realistic detached/high-Z spike (+5 * rms(dV) with deterministic random sign per faulty channel)
        bad_mask = ~mask_e0
        dv_fault = dv_clean.copy()
        rms_dv = float(np.sqrt(np.mean(dv_clean ** 2)))
        signs = rng.choice([-1.0, 1.0], size=int(bad_mask.sum()))
        dv_fault[bad_mask] += signs * (5.0 * rms_dv)

        Un, svn, Vtn, scn, trn = build_weighted_tikh_svd(J_use, p=0.0)
        _, lam_f = gcv_and_lcurve(Un, svn, trn, dv_clean[None, :], lam_grid)
        R_unm = projector_from_svd(Un, svn, Vtn, scn, trn, lam_f)

        # (a) Unmasked Tikhonov (p=0.0)
        ds_unm = R_unm @ dv_fault
        # (b) Huber IRLS directly on raw pre-projection residuals (p=0.0, NO P_perp before Huber!)
        ds_hub_raw, w_raw, _ = huber_irls_gn_solve(J_use, dv_fault, lam_rel=lam_f, p=0.0, precomputed_svd=(Un, svn, Vtn, scn, trn))
        # (c) Phase 3C smear-trap demo: apply unmasked mean-removal / rank-1 drift P_perp BEFORE Huber
        dv_cm = cm_remove(dv_fault[None, :])[0]
        J_cm = cm_remove(J_use.T).T
        ds_hub_post, _, _ = huber_irls_gn_solve(J_cm, dv_cm, lam_rel=lam_f, p=0.0)
        # (d) Dynamic e0 masking + rebuilt projector strictly on surviving channels (p=0.0, safe under blind spot!)
        J_m = J_use[mask_e0, :]
        dv_m = dv_fault[mask_e0]
        Um, svm, Vtm, scm, trm = build_weighted_tikh_svd(J_m, p=0.0)
        R_m = projector_from_svd(Um, svm, Vtm, scm, trm, lam_f)
        ds_msk = R_m @ dv_m
        # (e) NOSER blind-spot blow-up check (recomputing s_col^-0.5 on masked J_m!)
        Um_n, svm_n, Vtm_n, scm_n, trm_n = build_weighted_tikh_svd(J_m, p=0.50)
        ds_msk_noser_trap = projector_from_svd(Um_n, svm_n, Vtm_n, scm_n, trm_n, lam_f) @ dv_m

        for strat, ds_s, n_surv in [
            ("clean_baseline_Tikh", R_unm @ dv_clean, int(dv_clean.size)),
            ("unmasked_Tikh_e0fault", ds_unm, int(dv_clean.size)),
            ("Huber_IRLS_raw_residual", ds_hub_raw, int(dv_clean.size)),
            ("Huber_IRLS_post_CM_Pperp_trap", ds_hub_post, int(dv_clean.size)),
            ("dynamic_masked_e0_rebuilt", ds_msk, int(mask_e0.sum())),
            ("masked_e0_NOSER_blindspot_trap", ds_msk_noser_trap, int(mask_e0.sum())),
        ]:
            mp = greit_metrics(ds_s, nodes4, ref4_pos, R_norm=14.0, sign=+1.0)
            mn = greit_metrics(ds_s, nodes4, ref4_neg, R_norm=14.0, sign=-1.0)
            fault_rows.append({
                "tank": "KIT4_AgarCylinder",
                "pattern": pat_tag,
                "condition": "1o1_2Incs",
                "strategy": strat,
                "fault_scope": "SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME",
                "n_ch_total": int(dv_clean.size),
                "n_ch_surviving": n_surv,
                "n_bad_e0_ch": int(bad_mask.sum()),
                "pe_mm_pos": mp["pe_mm"],
                "sec8_pos": mp["sec8_ok"],
                "pe_mm_neg": mn["pe_mm"],
                "sec8_neg": mn["sec8_ok"],
            })
            print(f"  KIT4 {pat_tag:10s} {strat:30s} surv={n_surv:4d}/{dv_clean.size} "
                  f"+PE={mp['pe_mm']:5.1f}mm(S8={int(mp['sec8_ok'])}) -PE={mn['pe_mm']:5.1f}mm(S8={int(mn['sec8_ok'])})")

    # ==================================================================
    # PART 2: KIT5 HeadPhantom (32 el, 3D head tank, 18 target states)
    # ==================================================================
    print("\n=== PART 2: KIT5 HeadPhantom ===")
    k5_dir = EXT / "HeadPhantom/HeadPhantom/Data"
    J5_ship = scipy.io.loadmat(k5_dir / "J_HeadPhantom.mat")["J"]  # (2048, 8848)
    m5_inv = scipy.io.loadmat(k5_dir / "mesh_HeadPhantom_3D_inverse_8848.mat", simplify_cells=False)["mesh"]
    nodes5 = m5_inv["nodes"].flat[0]  # (8848, 3) cm
    R5_norm = float(np.max(np.linalg.norm(nodes5[:, :2], axis=1)))  # ~9.6 cm outer semi-axis

    # Build coarse 3D FVM-CEM head-tank surrogate using promoted src.fvm3d_cem!
    _, I5_sample = load_h5_mat(k5_dir / "3o10_HeadPhantom_Middle_NoInc_1.mat")
    print("Building coarse 3D FVM-CEM KIT5 surrogate (src.fvm3d_cem, h=8.0 mm)...")
    k5_sur = build_kit5_surrogate_fvm3d(I5_sample)
    print(f"KIT5 src.fvm3d_cem surrogate: n_act={k5_sur['n_act']} h={k5_sur['h_mm']} mm "
          f"sym={k5_sur['sym_err']:.2e} recip={k5_sur['stats']['recip_err']:.2e} "
          f"gauge={k5_sur['stats']['gauge_err']:.2e} solve={k5_sur['stats']['solve_time_s']:.2f}s total={k5_sur['build_s']:.2f}s")
    V5_ref0, _ = load_h5_mat(k5_dir / "3o10_HeadPhantom_Middle_NoInc_1.mat")
    corr_k5_vref = float(np.corrcoef(k5_sur["v_pred_full"], V5_ref0.reshape(-1))[0, 1])
    print(f"  KIT5 V_ref fit vs src.fvm3d_cem (no skull): full2048 r={corr_k5_vref:.5f}")

    # Load all 18 target cases (averaged over repeats where duplicates exist? Better: evaluate ALL 18 target files individually for N=18!)
    k5_targets = [
        ("Middle", "NoSkull", "SmallInc", "3o10_HeadPhantom_Middle_NoInc_1.mat", "3o11_HeadPhantom_Middle_SmallInc_1.mat"),
        ("Middle", "NoSkull", "SmallInc_rep2", "3o10_HeadPhantom_Middle_NoInc_2.mat", "3o11_HeadPhantom_Middle_SmallInc_2.mat"),
        ("Middle", "NoSkull", "LargeInc", "3o10_HeadPhantom_Middle_NoInc_1.mat", "3o12_HeadPhantom_Middle_LargeInc_1.mat"),
        ("Middle", "NoSkull", "LargeInc_rep2", "3o10_HeadPhantom_Middle_NoInc_2.mat", "3o12_HeadPhantom_Middle_LargeInc_2.mat"),
        ("Middle", "Skull", "SmallInc", "3o13_HeadPhantom_Middle_Skull_NoInc_1.mat", "3o14_HeadPhantom_Middle_Skull_SmallInc_1.mat"),
        ("Middle", "Skull", "SmallInc_rep2", "3o13_HeadPhantom_Middle_Skull_NoInc_2.mat", "3o14_HeadPhantom_Middle_Skull_SmallInc_2.mat"),
        ("Middle", "Skull", "LargeInc", "3o13_HeadPhantom_Middle_Skull_NoInc_1.mat", "3o15_HeadPhantom_Middle_Skull_LargeInc_1.mat"),
        ("Middle", "Skull", "LargeInc_rep2", "3o13_HeadPhantom_Middle_Skull_NoInc_2.mat", "3o15_HeadPhantom_Middle_Skull_LargeInc_2.mat"),
        ("Back", "NoSkull", "SmallInc", "3o20_HeadPhantom_Back_NoInc.mat", "3o21_HeadPhantom_Back_SmallInc.mat"),
        ("Back", "NoSkull", "LargeInc", "3o20_HeadPhantom_Back_NoInc.mat", "3o22_HeadPhantom_Back_LargeInc.mat"),
        ("Back", "Skull", "SmallInc", "3o23_HeadPhantom_Back_Skull_NoInc.mat", "3o24_HeadPhantom_Back_Skull_SmallInc.mat"),
        ("Back", "Skull", "LargeInc", "3o23_HeadPhantom_Back_Skull_NoInc.mat", "3o25_HeadPhantom_Back_Skull_LargeInc.mat"),
        ("Front", "NoSkull", "SmallInc", "3o30_HeadPhantom_Front_NoInc.mat", "3o31_HeadPhantom_Front_SmallInc.mat"),
        ("Front", "NoSkull", "LargeInc", "3o30_HeadPhantom_Front_NoInc.mat", "3o32_HeadPhantom_Front_LargeInc.mat"),
        ("Front", "Skull", "SmallInc", "3o33_HeadPhantom_Front_Skull_NoInc_1.mat", "3o34_HeadPhantom_Front_Skull_SmallInc_1.mat"),
        ("Front", "Skull", "SmallInc_rep2", "3o33_HeadPhantom_Front_Skull_NoInc_2.mat", "3o34_HeadPhantom_Front_Skull_SmallInc_2.mat"),
        ("Front", "Skull", "LargeInc", "3o33_HeadPhantom_Front_Skull_NoInc_1.mat", "3o35_HeadPhantom_Front_Skull_LargeInc_1.mat"),
        ("Front", "Skull", "LargeInc_rep2", "3o33_HeadPhantom_Front_Skull_NoInc_2.mat", "3o35_HeadPhantom_Front_Skull_LargeInc_2.mat"),
    ]

    dvs5 = []
    dvs5_alpha = []
    v5_refs = []
    v5_tgts = []
    for _, _, _, rf, tf in k5_targets:
        V0, _ = load_h5_mat(k5_dir / rf)
        V1, _ = load_h5_mat(k5_dir / tf)
        v0f, v1f = V0.reshape(-1), V1.reshape(-1)
        dvs5.append(v1f - v0f)
        res_a, _ = rescale_alpha_real(v1f, v0f, normalize=False)
        dvs5_alpha.append(res_a)
        v5_refs.append(v0f)
        v5_tgts.append(v1f)
    DV5 = np.vstack(dvs5)  # (18, 2048)
    DV5_alpha = np.vstack(dvs5_alpha)

    # Precompute SVD for J5_ship (Tikh p=0.0, NOSER p=0.50) — note 2048x8848 takes ~10-15s once!
    print("Computing SVDs for J5_ship (2048 x 8848)...")
    t0 = time.perf_counter()
    U5t, sv5t, Vt5t, sc5t, tr5t = build_weighted_tikh_svd(J5_ship, p=0.0)
    U5n, sv5n, Vt5n, sc5n, tr5n = build_weighted_tikh_svd(J5_ship, p=0.50)
    print(f"  J5_ship SVDs ready in {time.perf_counter() - t0:.2f}s")

    # Select lambda_rel via median GCV / L-curve across all 18 frames (zero coord peeking!)
    _, lam5_t = gcv_and_lcurve(U5t, sv5t, tr5t, DV5, lam_grid)
    _, lam5_n = gcv_and_lcurve(U5n, sv5n, tr5n, DV5, lam_grid)
    print(f"  KIT5 L-curve median lam_rel: Tikh={lam5_t:.3e}, NOSER={lam5_n:.3e}")

    R5_t = projector_from_svd(U5t, sv5t, Vt5t, sc5t, tr5t, lam5_t)
    R5_n = projector_from_svd(U5n, sv5n, Vt5n, sc5n, tr5n, lam5_n)

    # Build consensus NoSkull reference centroid for each position (Middle, Back, Front)
    ref5_by_pos: Dict[str, np.ndarray] = {}
    for pos in ("Middle", "Back", "Front"):
        cens = []
        for idx, (p, sk, sz, _, _) in enumerate(k5_targets):
            if p == pos and sk == "NoSkull" and "LargeInc" in sz:
                ds_r = R5_t @ DV5[idx]
                mk = ds_r >= 0.5 * ds_r.max()
                w = ds_r[mk] ** 2
                cens.append((w[:, None] * nodes5[mk]).sum(axis=0) / w.sum())
        ref5_by_pos[pos] = np.mean(cens, axis=0)
        print(f"  KIT5 ref anchor [{pos:6s}] (NoSkull LargeInc Tikh consensus): {ref5_by_pos[pos].round(2)} cm")

    # Build TinyGN_grid96_k12 (2D projected XY polar grid G=96, rank k=12) on KIT5!
    R5_g, xy5_g, U5_f, V5_f = build_tinygn_projector(R5_n, nodes5[:, :2], r_max=R5_norm, n_r=6, n_th=16, rank=12)
    t0 = time.perf_counter()
    DS5_g_fp32 = (U5_f @ (V5_f @ DV5.T)).T  # (18, 96)
    ms5_g_fp32 = 1e3 * (time.perf_counter() - t0) / len(k5_targets)
    pred5_i8, ms5_g_i8, info5_i8 = eval_svd_int8_sim(U5_f, V5_f, DV5, xy5_g, th=0.50)

    # Also compute signed int8_sim reconstructions for GREIT metrics
    mx_v = np.max(np.abs(V5_f), axis=1)
    sV = np.where(mx_v > 0, mx_v / 127.0, 1.0).astype(np.float32)
    Vq = np.clip(np.round(V5_f / sV[:, None]), -127, 127).astype(np.int8)
    mx_u = np.max(np.abs(U5_f), axis=0)
    sU = np.where(mx_u > 0, mx_u / 127.0, 1.0).astype(np.float32)
    Uq = np.clip(np.round(U5_f / sU[None, :]), -127, 127).astype(np.int8)
    DS5_g_i8 = np.zeros_like(DS5_g_fp32)
    for i in range(len(k5_targets)):
        dv32 = DV5[i].astype(np.float32)
        sA = float(np.max(np.abs(dv32))) / 127.0 if np.max(np.abs(dv32)) > 0 else 1.0
        xq = np.clip(np.round(dv32 / sA), -127, 127).astype(np.int8)
        hq_f = (Vq.astype(np.int32) @ xq.astype(np.int32)).astype(np.float32) * (sV * np.float32(sA))
        mx_h = float(np.max(np.abs(hq_f * sU)))
        sH = mx_h / 127.0 if mx_h > 0 else 1.0
        hq = np.clip(np.round((hq_f * sU) / sH), -127, 127).astype(np.int8)
        DS5_g_i8[i] = ((Uq.astype(np.int32) @ hq.astype(np.int32)).astype(np.float32) * np.float32(sH)).astype(np.float64)

    # Precompute JJt once for fast KIT5 Huber IRLS
    col_sc5 = np.where(np.linalg.norm(J5_ship, axis=0) > 0, np.linalg.norm(J5_ship, axis=0), 1.0) ** (-0.50)
    Jw5 = J5_ship * col_sc5[None, :]
    JJt5 = Jw5 @ Jw5.T
    lam5_hub = float(lam5_n) * tr5n

    def huber5_fast(dv_vec: np.ndarray, k_huber: float = 1.345, n_iter: int = 12) -> tuple[np.ndarray, float]:
        t0_h = time.perf_counter()
        M = len(dv_vec)
        ds_w = Jw5.T @ np.linalg.solve(JJt5 + lam5_hub * np.eye(M), dv_vec)
        w = np.ones(M, dtype=np.float64)
        nf = 1e-6 * float(np.linalg.norm(dv_vec)) / np.sqrt(M)
        for _ in range(n_iter):
            r = dv_vec - Jw5 @ ds_w
            mad = float(np.median(np.abs(r)))
            sc = max(1.4826 * mad, nf, 1e-18)
            dl = k_huber * sc
            ar = np.abs(r)
            wn = np.where(ar <= dl, 1.0, dl / np.maximum(ar, 1e-30))
            sw = np.sqrt(wn)
            Aw = (sw[:, None] * JJt5) * sw[None, :]
            Aw.flat[:: M + 1] += lam5_hub
            yw = np.linalg.solve(Aw, sw * dv_vec)
            ds_w = Jw5.T @ (sw * yw)
            if float(np.max(np.abs(wn - w))) < 1e-4:
                break
            w = wn
        return col_sc5 * ds_w, 1e3 * (time.perf_counter() - t0_h)

    # Also build surrogate FVM3D SVD (2048 x n_act) for cross-check on 6 LargeInc frames (NoSkull + Skull)!
    print("Computing SVDs for KIT5 src.fvm3d_cem surrogate...")
    U5s, sv5s, Vt5s, sc5s, tr5s = build_weighted_tikh_svd(k5_sur["J_vox"], p=0.50)
    _, lam5_sur = gcv_and_lcurve(U5s, sv5s, tr5s, DV5, lam_grid)
    R5_sur = projector_from_svd(U5s, sv5s, Vt5s, sc5s, tr5s, lam5_sur)

    k5_plot_maps = {}
    t_all_tikh = []
    t_all_noser = []
    t_all_hub = []
    dpe_q_list = []
    cos_q_list = []

    for i, (pos, skull, size, rf, tf) in enumerate(k5_targets):
        dv = DV5[i]
        ref_xy = ref5_by_pos[pos]
        t0 = time.perf_counter(); ds_t = R5_t @ dv; ms_t = 1e3 * (time.perf_counter() - t0)
        t0 = time.perf_counter(); ds_n = R5_n @ dv; ms_n = 1e3 * (time.perf_counter() - t0)
        ds_h, ms_h = huber5_fast(dv)
        t_all_tikh.append(ms_t); t_all_noser.append(ms_n); t_all_hub.append(ms_h)

        def check_region_ok(y_cm: float) -> float:
            if pos == "Back": return float(y_cm < -2.0)
            if pos == "Front": return float(y_cm > 2.5)
            return float(-2.0 <= y_cm <= 2.5)

        for mname, ds_m, crd, lam_u, ms_u in [
            ("Tikhonov_Lcurve", ds_t, nodes5, lam5_t, ms_t),
            ("NOSER_p050_Lcurve", ds_n, nodes5, lam5_n, ms_n),
            ("TinyGN_grid96_k12_fp32", DS5_g_fp32[i], xy5_g, lam5_n, ms5_g_fp32),
            ("TinyGN_grid96_k12_int8sim", DS5_g_i8[i], xy5_g, lam5_n, ms5_g_i8),
            ("Huber_IRLS_GN_p050", ds_h, nodes5, lam5_n, ms_h),
        ]:
            met = greit_metrics(ds_m, crd, ref_xy, R_norm=R5_norm, sign=+1.0)
            met["region_ok"] = check_region_ok(met["pred_y"])
            met["side_ok"] = float(met["pred_x"] > 0.0)
            recon_rows.append({
                "tank": "KIT5_HeadPhantom",
                "mesh_source": "SHIPPED_MESH_EXACT",
                "pattern": "full_2048",
                "condition": f"{pos}_{size}",
                "skull": skull,
                "method": mname,
                "lam_rel": lam_u,
                "tuning_rule": "median L-curve across 18 frames (zero coord peeking)",
                "ref_anchor": "REL_TO_SHIPPED_NOSKULL_CONSENSUS",
                "cpu_ms_per_frame": ms_u,
                "timing_scope": DESKTOP_CPU_TIMING_TAG,
                **met,
            })

        # Also log src.fvm3d_cem surrogate on non-dup LargeInc & SmallInc (12 canonical frames)
        if "rep2" not in size:
            t0 = time.perf_counter(); ds_s = R5_sur @ dv; ms_s = 1e3 * (time.perf_counter() - t0)
            met_s = greit_metrics(ds_s, k5_sur["coords_cm"], ref_xy, R_norm=R5_norm, sign=+1.0)
            met_s["region_ok"] = check_region_ok(met_s["pred_y"])
            met_s["side_ok"] = float(met_s["pred_x"] > 0.0)
            recon_rows.append({
                "tank": "KIT5_HeadPhantom",
                "mesh_source": "SURROGATE_TANK_MESH_APPROX_fvm3d",
                "pattern": "full_2048",
                "condition": f"{pos}_{size}",
                "skull": skull,
                "method": "NOSER_p050_fvm3d_surrogate",
                "lam_rel": lam5_sur,
                "tuning_rule": "median L-curve across 18 frames (zero coord peeking)",
                "ref_anchor": "REL_TO_SHIPPED_NOSKULL_CONSENSUS",
                "cpu_ms_per_frame": ms_s,
                "timing_scope": DESKTOP_CPU_TIMING_TAG,
                **met_s,
            })

        # Quant delta
        m_fp = greit_metrics(DS5_g_fp32[i], xy5_g, ref_xy, R_norm=R5_norm, sign=+1.0)
        m_i8 = greit_metrics(DS5_g_i8[i], xy5_g, ref_xy, R_norm=R5_norm, sign=+1.0)
        dpe_q_list.append(m_i8["pe_mm"] - m_fp["pe_mm"])
        cos_q = float(np.dot(DS5_g_fp32[i], DS5_g_i8[i]) / (np.linalg.norm(DS5_g_fp32[i]) * np.linalg.norm(DS5_g_i8[i])))
        cos_q_list.append(cos_q)

        # Save Front_Skull_LargeInc, Back_Skull_LargeInc, Middle_Skull_LargeInc for plot
        if size == "LargeInc" and skull in ("Skull", "NoSkull"):
            k5_plot_maps[f"{pos}_{skull}_LargeInc"] = {
                "nodes": nodes5,
                "ds_tikh": ds_t,
                "ds_noser": ds_n,
                "ref_xy": ref_xy,
                "coords_sur": k5_sur["coords_cm"],
                "ds_sur": R5_sur @ dv,
            }

    quant_rows.append({
        "tank": "KIT5_HeadPhantom",
        "mesh_source": "SHIPPED_MESH_EXACT",
        "pattern": "full_2048",
        "n_ch": 2048,
        "grid_G": 96,
        "rank_k": 12,
        "est_int8_bytes": info5_i8["total_bytes"],
        "macs_per_frame": info5_i8["macs"],
        "byte_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
        "fp32_pe_mm_pos": float(np.median([r["pe_mm"] for r in recon_rows if r["tank"]=="KIT5_HeadPhantom" and r["method"]=="TinyGN_grid96_k12_fp32"])),
        "int8_pe_mm_pos": float(np.median([r["pe_mm"] for r in recon_rows if r["tank"]=="KIT5_HeadPhantom" and r["method"]=="TinyGN_grid96_k12_int8sim"])),
        "d_pe_mm_pos": float(np.median(dpe_q_list)),
        "fp32_pe_mm_neg": np.nan,
        "int8_pe_mm_neg": np.nan,
        "d_pe_mm_neg": np.nan,
        "cos_ds_fp32_i8": float(np.median(cos_q_list)),
        "ms_fp32": ms5_g_fp32,
        "ms_int8sim": ms5_g_i8,
    })

    # --- Drift mitigation check on KIT5 18 frames (raw vs alpha_real vs rank1_detrend vs cm_remove) ---
    DV5_r1, _ = rank1_detrend(DV5)
    DV5_cm = cm_remove(DV5)
    drift_summary = {}
    for dname, Dmat, J_d in [
        ("raw", DV5, J5_ship),
        ("rescale_alpha_real", DV5_alpha, J5_ship),
        ("rank1_detrend", DV5_r1, J5_ship),
        ("cm_remove", DV5_cm, cm_remove(J5_ship.T).T),
    ]:
        pes, s8s = [], []
        R_d = R5_n if J_d is J5_ship else projector_from_svd(*build_weighted_tikh_svd(J_d, p=0.50), lam5_n)
        for i, (pos, skull, _, _, _) in enumerate(k5_targets):
            if skull == "Skull":
                met = greit_metrics(R_d @ Dmat[i], nodes5, ref5_by_pos[pos], R_norm=R5_norm, sign=+1.0)
                pes.append(met["pe_mm"]); s8s.append(met["sec8_ok"])
        drift_summary[dname] = {"skull_med_pe_mm": float(np.median(pes)), "skull_sec8_acc": float(np.mean(s8s))}
    print("KIT5 Skull (n=9) drift mitigation ablation (NOSER p=0.50):", drift_summary)

    # --- KIT5 e0 fault stress test across the 6 canonical Skull states (Middle/Back/Front x Small/Large) ---
    print("\n--- KIT5 e0 fault stress test (6 canonical Skull frames, full_2048, p=0.0 safe under blind spot) ---")
    mask5_e0 = build_single_ended_e0_mask(I5_sample, bad_el=0)
    bad5 = ~mask5_e0
    J5_m = J5_ship[mask5_e0, :]
    U5m, sv5m, Vt5m, sc5m, tr5m = build_weighted_tikh_svd(J5_m, p=0.0)
    R5_m = projector_from_svd(U5m, sv5m, Vt5m, sc5m, tr5m, lam5_t)
    # Also NOSER blind-spot check on masked KIT5
    U5m_n, sv5m_n, Vt5m_n, sc5m_n, tr5m_n = build_weighted_tikh_svd(J5_m, p=0.50)
    R5_m_noser_trap = projector_from_svd(U5m_n, sv5m_n, Vt5m_n, sc5m_n, tr5m_n, lam5_n)

    JJt5_t = J5_ship @ J5_ship.T
    lam5_t_abs = float(lam5_t) * tr5t

    def huber5_p0(dv_vec: np.ndarray, k_huber: float = 1.345, n_iter: int = 12) -> tuple[np.ndarray, float]:
        t0_h = time.perf_counter()
        M = len(dv_vec)
        ds_w = J5_ship.T @ np.linalg.solve(JJt5_t + lam5_t_abs * np.eye(M), dv_vec)
        w = np.ones(M, dtype=np.float64)
        nf = 1e-6 * float(np.linalg.norm(dv_vec)) / np.sqrt(M)
        for _ in range(n_iter):
            r = dv_vec - J5_ship @ ds_w
            sc = max(1.4826 * float(np.median(np.abs(r))), nf, 1e-18)
            dl = k_huber * sc
            wn = np.where(np.abs(r) <= dl, 1.0, dl / np.maximum(np.abs(r), 1e-30))
            sw = np.sqrt(wn)
            Aw = (sw[:, None] * JJt5_t) * sw[None, :]
            Aw.flat[:: M + 1] += lam5_t_abs
            ds_w = J5_ship.T @ (sw * np.linalg.solve(Aw, sw * dv_vec))
            if float(np.max(np.abs(wn - w))) < 1e-4:
                break
            w = wn
        return ds_w, 1e3 * (time.perf_counter() - t0_h)

    J5_cm = cm_remove(J5_ship.T).T
    JJt5_cm = J5_cm @ J5_cm.T
    tr5_cm = float(np.sum(J5_cm * J5_cm) / J5_cm.shape[0])
    lam5_cm = float(lam5_t) * tr5_cm

    k5_fault_idxs = [i for i, (p, sk, sz, _, _) in enumerate(k5_targets) if sk == "Skull" and "rep2" not in sz]
    for i in k5_fault_idxs:
        pos, skull, size, _, _ = k5_targets[i]
        dv_c = DV5[i]
        dv_f = dv_c.copy()
        rms = float(np.sqrt(np.mean(dv_c ** 2)))
        dv_f[bad5] += rng.choice([-1.0, 1.0], size=int(bad5.sum())) * (5.0 * rms)

        # (a) clean baseline Tikhonov (p=0.0)
        ds_cl = R5_t @ dv_c
        # (b) unmasked Tikhonov (p=0.0)
        ds_un = R5_t @ dv_f
        # (c) Huber IRLS raw residual (p=0.0)
        ds_hr, _ = huber5_p0(dv_f)
        # (d) Phase 3C smear trap: CM-removal P_perp before Huber (p=0.0)
        dv_f_cm = cm_remove(dv_f[None, :])[0]
        M = len(dv_f_cm)
        dw_c = J5_cm.T @ np.linalg.solve(JJt5_cm + lam5_cm * np.eye(M), dv_f_cm)
        w = np.ones(M)
        nf = 1e-6 * float(np.linalg.norm(dv_f_cm)) / np.sqrt(M)
        for _ in range(12):
            r = dv_f_cm - J5_cm @ dw_c
            sc = max(1.4826 * float(np.median(np.abs(r))), nf, 1e-18)
            dl = 1.345 * sc
            wn = np.where(np.abs(r) <= dl, 1.0, dl / np.maximum(np.abs(r), 1e-30))
            sw = np.sqrt(wn)
            Aw = (sw[:, None] * JJt5_cm) * sw[None, :]
            Aw.flat[:: M + 1] += lam5_cm
            dw_c = J5_cm.T @ (sw * np.linalg.solve(Aw, sw * dv_f_cm))
            if float(np.max(np.abs(wn - w))) < 1e-4:
                break
            w = wn
        ds_hp = dw_c
        # (e) Dynamic e0 masking + rebuilt projector (p=0.0)
        ds_mk = R5_m @ dv_f[mask5_e0]
        # (f) Masked e0 with un-floored NOSER p=0.50 (blind-spot trap)
        ds_mk_nt = R5_m_noser_trap @ dv_f[mask5_e0]

        for strat, ds_s, ns in [
            ("clean_baseline_Tikh", ds_cl, 2048),
            ("unmasked_Tikh_e0fault", ds_un, 2048),
            ("Huber_IRLS_raw_residual", ds_hr, 2048),
            ("Huber_IRLS_post_CM_Pperp_trap", ds_hp, 2048),
            ("dynamic_masked_e0_rebuilt", ds_mk, int(mask5_e0.sum())),
            ("masked_e0_NOSER_blindspot_trap", ds_mk_nt, int(mask5_e0.sum())),
        ]:
            met = greit_metrics(ds_s, nodes5, ref5_by_pos[pos], R_norm=R5_norm, sign=+1.0)
            fault_rows.append({
                "tank": "KIT5_HeadPhantom",
                "pattern": "full_2048",
                "condition": f"Skull_{pos}_{size}",
                "strategy": strat,
                "fault_scope": "SYNTHETIC_E0_FAULT_INJECTED_INTO_REAL_FRAME",
                "n_ch_total": 2048,
                "n_ch_surviving": ns,
                "n_bad_e0_ch": int(bad5.sum()),
                "pe_mm_pos": met["pe_mm"],
                "sec8_pos": met["sec8_ok"],
                "pe_mm_neg": np.nan,
                "sec8_neg": np.nan,
            })

    # Write CSVs (union of keys so optional KIT5 fields like region_ok/side_ok never error)
    def write_csv(path: pathlib.Path, rows: List[dict]) -> None:
        fields: List[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    write_csv(RES_DIR / "expB_real_recon_metrics.csv", recon_rows)
    write_csv(RES_DIR / "expB_tinygn_quant_and_budget.csv", quant_rows)
    write_csv(RES_DIR / "expB_real_e0_fault_check.csv", fault_rows)

    # Save compact plotting cache inside lit_cache/ (strictly excluded from git & archive!)
    np.savez_compressed(
        CACHE_DIR / "plot_cache_expB.npz",
        k4_nodes=k4_plot_maps["shipped_full"]["nodes"],
        k4_xy_g=k4_plot_maps["shipped_full"]["xy_g"],
        k4_tikh=k4_plot_maps["shipped_full"]["Tikhonov"],
        k4_noser=k4_plot_maps["shipped_full"]["NOSER"],
        k4_tinygn_i8=k4_plot_maps["shipped_full"]["TinyGN_i8"],
        k4_huber=k4_plot_maps["shipped_full"]["Huber_IRLS"],
        k4_ref_pos=ref4_pos,
        k4_ref_neg=ref4_neg,
        k4_sur_xy=k4_plot_maps["cem2d_adj208"]["nodes"],
        k4_sur_noser=k4_plot_maps["cem2d_adj208"]["NOSER"],
        k5_nodes=nodes5,
        k5_front_sk_tikh=k5_plot_maps["Front_Skull_LargeInc"]["ds_tikh"],
        k5_front_sk_noser=k5_plot_maps["Front_Skull_LargeInc"]["ds_noser"],
        k5_back_sk_noser=k5_plot_maps["Back_Skull_LargeInc"]["ds_noser"],
        k5_mid_sk_noser=k5_plot_maps["Middle_Skull_LargeInc"]["ds_noser"],
        k5_front_ns_noser=k5_plot_maps["Front_NoSkull_LargeInc"]["ds_noser"],
        k5_sur_coords=k5_sur["coords_cm"],
        k5_front_sk_sur=k5_plot_maps["Front_Skull_LargeInc"]["ds_sur"],
        k5_ref_mid=ref5_by_pos["Middle"],
        k5_ref_back=ref5_by_pos["Back"],
        k5_ref_front=ref5_by_pos["Front"],
    )

    # Save Exp B summary JSON
    expB_summary = {
        "wall_time_s": round(time.perf_counter() - t_start, 2),
        "seed": SEED,
        "cross_domain_transfer": {
            "KIT4_AgarCylinder": "CROSS_DOMAIN_TRANSFER_SKIPPED: PROTOCOL_OR_GEOMETRY_MISMATCH (freq UNKNOWN, dual opposite-sign inclusions 2.26x/0.50x vs single-inc training, +7.03 deg CCW el[0] offset, 7 cm cylinder height vs 2D unit-depth slice)",
            "KIT5_HeadPhantom": "CROSS_DOMAIN_TRANSFER_SKIPPED: PROTOCOL_OR_GEOMETRY_MISMATCH (32-el 3D head vs 16-el 2D ring, 4 non-adj_d1 patterns skip5/non-uniform/skip1/skip3 on even electrodes, freq UNKNOWN)",
        },
        "surrogate_checks": {
            "KIT4_cem2d": {
                "n_nodes": k4_sur["n_nodes"], "n_tri": k4_sur["n_tri"],
                "sym_err": k4_sur["sym_err"], "recip_err": k4_sur["recip_err"],
                "vref_corr_full1264": corr_full_pred, "vref_corr_adj208": corr_adj_pred,
                "build_s": round(k4_sur["build_s"], 3),
            },
            "KIT5_fvm3d_cem": {
                "n_act": k5_sur["n_act"], "h_mm": k5_sur["h_mm"],
                "sym_err": k5_sur["sym_err"], "recip_err": k5_sur["stats"]["recip_err"],
                "gauge_err": k5_sur["stats"]["gauge_err"], "solve_s": k5_sur["stats"]["solve_time_s"],
                "vref_corr_full2048_noskull": corr_k5_vref, "build_s": round(k5_sur["build_s"], 3),
            },
        },
        "lambda_rel_lcurve": {
            "KIT4_shipped_full_tikh": lam_l_k4_ref,
            "KIT5_shipped_full_tikh": lam5_t,
            "KIT5_shipped_full_noser": lam5_n,
            "KIT5_fvm3d_surrogate_noser": lam5_sur,
        },
        "kit5_drift_ablation_skull_n9": drift_summary,
        "kit5_timing_ms_median": {
            "Tikhonov_Lcurve": float(np.median(t_all_tikh)),
            "NOSER_p050_Lcurve": float(np.median(t_all_noser)),
            "TinyGN_grid96_k12_fp32": ms5_g_fp32,
            "TinyGN_grid96_k12_int8sim": ms5_g_i8,
            "Huber_IRLS_GN_p050": float(np.median(t_all_hub)),
        },
    }
    (RES_DIR / "expB_summary.json").write_text(json.dumps(expB_summary, indent=2))

    # Print crisp summary tables
    print("\n=== KIT5 RECON SUMMARY (n=18 target states, SHIPPED_MESH_EXACT) ===")
    for m in ["Tikhonov_Lcurve", "NOSER_p050_Lcurve", "TinyGN_grid96_k12_fp32", "TinyGN_grid96_k12_int8sim", "Huber_IRLS_GN_p050"]:
        sub = [r for r in recon_rows if r["tank"]=="KIT5_HeadPhantom" and r["mesh_source"]=="SHIPPED_MESH_EXACT" and r["method"]==m]
        print(f"  {m:28s}: PE={np.median([r['pe_mm'] for r in sub]):5.2f}mm  PE/R={np.median([r['pe_r'] for r in sub]):.3f}  "
              f"MAE={np.median([r['mae_deg'] for r in sub]):5.2f}°  S8={np.mean([r['sec8_ok'] for r in sub]):.3f}  "
              f"Reg={np.mean([r['region_ok'] for r in sub]):.3f}  RES={np.median([r['res'] for r in sub]):.3f}  "
              f"ms={np.median([r['cpu_ms_per_frame'] for r in sub]):.3f}")

    print("\n=== KIT5 e0 FAULT SUMMARY (n=6 canonical Skull frames, full_2048, p=0.0) ===")
    for st in ["clean_baseline_Tikh", "unmasked_Tikh_e0fault", "Huber_IRLS_raw_residual", "Huber_IRLS_post_CM_Pperp_trap", "dynamic_masked_e0_rebuilt", "masked_e0_NOSER_blindspot_trap"]:
        sub = [r for r in fault_rows if r["tank"]=="KIT5_HeadPhantom" and r["strategy"]==st]
        print(f"  {st:32s}: surv={sub[0]['n_ch_surviving']:4d}/2048  med_PE={np.median([r['pe_mm_pos'] for r in sub]):6.2f}mm  S8={np.mean([r['sec8_pos'] for r in sub]):.3f}")

    print(f"\nDONE Exp B in {time.perf_counter() - t_start:.2f}s")


if __name__ == "__main__":
    main()
