"""Complex-symmetric 3D Cell-Centered FVM-CEM solver for Stage 3B-Explore-fdEIT-3D.

Physics & numerics:
  - Admittivity: gamma(w) = sigma(w) + j * w * eps0 * eps_r(w) (complex128).
  - Matrix A is complex-symmetric NON-Hermitian (A = A^T != A^H).
    NEVER use Hermitian scipy.sparse.linalg.cg on complex A.
  - Supports Jacobi-COCG (bilinear x^T y), SSOR-COCG (Numba complex-symmetric),
    Jacobi-BiCGSTAB, and Jacobi-GMRES(50).
  - Smooth sub-voxel Gaussian surface-weighted Robin electrode patches ensure C^inf
    continuous displacement sensitivity for 3D tangential & axial jitter tests.
  - Imports excitation protocols & calibration helpers directly from src/.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

REPO_DIR = Path("/content/EIT-Project")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# Reuse Gmsh reader read-only from stage3b_explore_3d
PRIOR_3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_3d" / "scripts"
if str(PRIOR_3D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PRIOR_3D_SCRIPTS))

from inspect_msh import parse_gmsh_msh  # noqa: E402
from src.features import calibrate_ci_complex  # noqa: E402
from src.protocols import (  # noqa: E402
    build_excitation_protocol,
    extract_protocol_voltages_from_basis,
)

DIEL_JSON = REPO_DIR / "configs" / "dielectric_params.json"
MSH_PATH = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381" / "realistic_tet_mesh_6c.msh"
PRIOR_STEP2_JSON = REPO_DIR / "eit_audit" / "stage3b_explore_3d" / "results" / "step2_2d_cem.json"
PRIOR_STEP3_JSON = REPO_DIR / "eit_audit" / "stage3b_explore_3d" / "results" / "step3_3d_check.json"
PRIOR_FDEIT_CSV = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit" / "results" / "exp1_fdeit_pathology_separation.csv"

Z_BELT_MM = 56.0
PROT_NAMES = ("adj_d1", "skip3_d4", "skip5_d6", "opp_unique_d8", "hybrid_full")
# Tissue label mapping after tag+1 shift (0 = Air)
TAG_NAMES = {
    0: "air",
    1: "scalp",
    2: "compact_skull",
    3: "spongiosa",
    4: "csf",
    5: "gray_matter",
    6: "white_matter",
}


# ---------------------------------------------------------------------------
# Dielectric parameter loader (strictly from configs/dielectric_params.json)
# ---------------------------------------------------------------------------

def load_dielectric_config(path: Path = DIEL_JSON) -> Dict:
    data = json.loads(Path(path).read_text())
    slots = data["dual_frequency_slots_for_phase3b"]
    eps0 = float(slots["physical_constants"]["eps0_F_m"])
    f1 = float(slots["f1_hz"])
    f2 = float(slots["f2_hz"])
    t = slots["tissues"]
    yang = slots["contact_impedance_anchor_yang2017"]
    z_yang_10k = complex(yang["areal_z_10kHz_ohm_m2_est"][0], yang["areal_z_10kHz_ohm_m2_est"][1])
    z_yang_100k = complex(yang["areal_z_100kHz_ohm_m2_est"][0], yang["areal_z_100kHz_ohm_m2_est"][1])
    a_elec_cm2 = float(yang["electrode_area_cm2_nominal"])

    def _pair(entry: Dict) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return (
            (float(entry["sigma_f1"]), float(entry["eps_r_f1"])),
            (float(entry["sigma_f2"]), float(entry["eps_r_f2"])),
        )

    canc = t["compact_skull"]["sensitivity_cancellous"]
    wm = _pair(t["white_matter"])
    gbm = _pair(t["glioblastoma"])
    edema = _pair(t["vasogenic_edema"])
    hem_fresh = _pair(t["hemorrhage"]["fresh_blood_gabriel"])
    hem_clot = _pair(t["hemorrhage"]["clotted_blood_yang2016"])

    bg_d1 = {
        1: _pair(t["scalp"]),
        2: _pair(t["compact_skull"]),
        3: _pair(t["compact_skull"]),  # D1 default: spongiosa = compact_skull
        4: _pair(t["csf"]),
        5: _pair(t["gray_matter"]),
        6: wm,
    }
    bg_d2 = dict(bg_d1)
    bg_d2[3] = _pair(canc)  # D2 sensitivity: spongiosa = bone_cancellous

    # Match stage3b_explore_fdeit control naming verbatim
    pathologies = {
        "glioblastoma_disp": gbm,
        "glioblastoma_flat_sig": ((0.375, gbm[0][1]), (0.375, gbm[1][1])),
        "glioblastoma_nondisp": ((0.375, wm[0][1]), (0.375, wm[1][1])),
        "vasogenic_edema": edema,
        "hemorrhage_fresh": hem_fresh,
        "hemorrhage_clotted": hem_clot,
    }

    provenance = {
        "schema_version": data["schema_version"],
        "scalp": t["scalp"]["verification_status"],
        "compact_skull": t["compact_skull"]["verification_status"],
        "csf": t["csf"]["verification_status"],
        "gray_matter": t["gray_matter"]["verification_status"],
        "white_matter": t["white_matter"]["verification_status"],
        "glioblastoma": f"{t['glioblastoma']['verification_status']} / {t['glioblastoma']['doi_or_db']}",
        "vasogenic_edema": f"{t['vasogenic_edema']['verification_status']} / {t['vasogenic_edema']['doi_or_db']}",
        "hemorrhage": t["hemorrhage"]["verification_status"],
        "hemorrhage_clotted_eps_r": t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_status"],
        "yang2017_contact": yang["verification_status"],
    }

    return {
        "eps0": eps0,
        "f1_hz": f1,
        "f2_hz": f2,
        "z_yang_10k": z_yang_10k,
        "z_yang_100k": z_yang_100k,
        "z_flat": 0.01 + 0.0j,
        "a_elec_m2": a_elec_cm2 * 1e-4,
        "bg_d1": bg_d1,
        "bg_d2": bg_d2,
        "pathologies": pathologies,
        "provenance": provenance,
        "raw_promotion_metadata": data.get("promotion_metadata", {}),
    }


def admittivity(sigma: float | np.ndarray, eps_r: float | np.ndarray, freq_hz: float, eps0: float) -> np.ndarray | complex:
    omega = 2.0 * np.pi * freq_hz
    return np.asarray(sigma, dtype=np.float64) + 1j * (omega * eps0 * np.asarray(eps_r, dtype=np.float64))


def make_bg_gamma_active(vol_active_labels: np.ndarray, bg_dict: Dict, freq_idx: int, freq_hz: float, eps0: float) -> np.ndarray:
    """Return complex128 vector of admittivity for all active voxels (labels 1..6)."""
    lut = np.zeros(7, dtype=np.complex128)
    for lbl in range(1, 7):
        sig, er = bg_dict[lbl][freq_idx]
        lut[lbl] = admittivity(sig, er, freq_hz, eps0)
    return lut[vol_active_labels]


# ---------------------------------------------------------------------------
# Protocol helpers (wrapping src.protocols directly)
# ---------------------------------------------------------------------------

def build_protocols(names: Sequence[str] = PROT_NAMES, n_el: int = 16) -> Dict[str, Tuple]:
    return {name: build_excitation_protocol(name, n_el=n_el) for name in names}


def extract_all_protocols(U_mat: np.ndarray, protos: Dict[str, Tuple]) -> Dict[str, np.ndarray]:
    """Extract bipolar voltages from U_mat[meas_el, src_el] using src.protocols."""
    E = U_mat.T  # src.protocols expects E[src, meas_el]
    out: Dict[str, np.ndarray] = {}
    for name, plist in protos.items():
        if len(plist) == 1:
            out[name] = extract_protocol_voltages_from_basis(E, plist[0])
        else:
            out[name] = np.concatenate([extract_protocol_voltages_from_basis(E, p) for p in plist])
    return out


# ---------------------------------------------------------------------------
# Voxelization & precomputed 3D FVM topology
# ---------------------------------------------------------------------------

def voxelize_msh(
    nodes_xyz: np.ndarray,
    tet_nodes: np.ndarray,
    tet_phys_tag: np.ndarray,
    spacing_mm: float = 4.0,
    z_belt_mm: float = Z_BELT_MM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact tag+1 barycentric voxelization centered on z_belt_mm (0=Air, 1..6=mesh tags 0..5)."""
    t0 = time.perf_counter()
    cen = nodes_xyz[tet_nodes].mean(axis=1)
    tree = cKDTree(cen)
    tet_lbl = (tet_phys_tag + 1).astype(np.uint8)

    bb_min = nodes_xyz.min(axis=0)
    bb_max = nodes_xyz.max(axis=0)
    z_lo = z_belt_mm - spacing_mm * np.ceil((z_belt_mm - bb_min[2] + spacing_mm) / spacing_mm)
    z_hi = z_belt_mm + spacing_mm * np.ceil((bb_max[2] - z_belt_mm + spacing_mm) / spacing_mm)
    xs = np.arange(np.floor(bb_min[0]) - spacing_mm, np.ceil(bb_max[0]) + spacing_mm + 0.1, spacing_mm, dtype=np.float32)
    ys = np.arange(np.floor(bb_min[1]) - spacing_mm, np.ceil(bb_max[1]) + spacing_mm + 0.1, spacing_mm, dtype=np.float32)
    zs = np.arange(z_lo, z_hi + 0.1, spacing_mm, dtype=np.float32)
    nx, ny, nz = len(xs), len(ys), len(zs)
    iz_belt = int(np.argmin(np.abs(zs - z_belt_mm)))
    assert abs(float(zs[iz_belt]) - z_belt_mm) < 1e-3, f"z_belt mismatch: {zs[iz_belt]}"

    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([XX.ravel(), YY.ravel()])
    vol = np.zeros((nx, ny, nz), dtype=np.uint8)
    for iz, zv in enumerate(zs):
        pts = np.column_stack([xy_flat, np.full(len(xy_flat), zv, dtype=np.float32)])
        dists, idxs = tree.query(pts, k=1, workers=2)
        lbl = np.zeros(len(pts), dtype=np.uint8)
        fast_in = dists <= 1.2
        lbl[fast_in] = tet_lbl[idxs[fast_in]]
        border = np.where((dists > 1.2) & (dists <= 8.0))[0]
        if len(border) > 0:
            bpts = pts[border]
            _, kidxs = tree.query(bpts, k=12, workers=2)
            p = nodes_xyz[tet_nodes[kidxs]]
            p0 = p[:, :, 0]
            e1 = p[:, :, 1] - p0
            e2 = p[:, :, 2] - p0
            e3 = p[:, :, 3] - p0
            c23 = np.cross(e2, e3)
            det = np.einsum("mki,mki->mk", e1, c23)
            inv_det = np.where(np.abs(det) > 1e-12, 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0), 0.0)
            r = bpts[:, None, :] - p0
            u = np.einsum("mki,mki->mk", r, c23) * inv_det
            v = np.einsum("mki,mki->mk", r, np.cross(e3, e1)) * inv_det
            w = np.einsum("mki,mki->mk", r, np.cross(e1, e2)) * inv_det
            ok = (np.abs(det) > 1e-12) & (u >= -1e-4) & (v >= -1e-4) & (w >= -1e-4) & (u + v + w <= 1.0 + 1e-4)
            hits = np.where(ok.any(axis=1))[0]
            fk = np.argmax(ok[hits], axis=1)
            lbl[border[hits]] = tet_lbl[kidxs[hits, fk]]
        sl = lbl.reshape(nx, ny)
        filled = binary_fill_holes(sl > 0)
        holes = np.argwhere(filled & (sl == 0))
        if len(holes) > 0:
            hpts = np.column_stack([xs[holes[:, 0]], ys[holes[:, 1]], np.full(len(holes), zv, dtype=np.float32)])
            _, hi = tree.query(hpts, k=1, workers=2)
            sl[holes[:, 0], holes[:, 1]] = tet_lbl[hi]
        vol[:, :, iz] = sl

    dt = time.perf_counter() - t0
    print(f"Voxelized {spacing_mm:.1f} mm in {dt:.1f}s: shape=({nx},{ny},{nz}), active={(vol>0).sum():,}, iz_belt={iz_belt} (z={zs[iz_belt]:.1f} mm)")
    return vol, xs, ys, zs, iz_belt


@dataclass
class FVM3DGrid:
    vol: np.ndarray
    xs: np.ndarray
    ys: np.ndarray
    zs: np.ndarray
    iz_belt: int
    spacing_mm: float
    h_m: float
    center_xy: np.ndarray
    idx_map: np.ndarray
    act_labels: np.ndarray
    act_xyz: np.ndarray      # (n_act, 3) float64 mm
    n_act: int
    pair_i0: np.ndarray      # interior face pairs (int32)
    pair_i1: np.ndarray
    # Exposed lateral boundary faces (for smooth electrode placement)
    bnd_ci: np.ndarray       # (n_bnd,) active cell index
    bnd_fx: np.ndarray       # (n_bnd,) face center x (mm)
    bnd_fy: np.ndarray       # (n_bnd,) face center y (mm)
    bnd_fz: np.ndarray       # (n_bnd,) face center z (mm)
    bnd_theta: np.ndarray    # (n_bnd,) atan2(fy-yc, fx-xc) rad
    bnd_r: np.ndarray        # (n_bnd,) radial distance in XY from center_xy (mm)
    bnd_iz: np.ndarray       # (n_bnd,) int32
    bnd_ix: np.ndarray       # (n_bnd,) int32
    bnd_iy: np.ndarray       # (n_bnd,) int32
    bnd_dx: np.ndarray       # (n_bnd,) int8
    bnd_dy: np.ndarray       # (n_bnd,) int8


def build_fvm_grid(
    vol: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    iz_belt: int,
    center_xy: Sequence[float],
    z_band_mm: Tuple[float, float] = (16.0, 100.0),
) -> FVM3DGrid:
    nx, ny, nz = vol.shape
    spacing_mm = float(xs[1] - xs[0])
    h_m = spacing_mm * 1e-3
    active = vol > 0
    idx_map = np.full((nx, ny, nz), -1, dtype=np.int32)
    act_coords = np.argwhere(active)
    n_act = len(act_coords)
    idx_map[active] = np.arange(n_act, dtype=np.int32)
    act_labels = vol[active].copy()
    act_xyz = np.column_stack([
        xs[act_coords[:, 0]].astype(np.float64),
        ys[act_coords[:, 1]].astype(np.float64),
        zs[act_coords[:, 2]].astype(np.float64),
    ])

    i0_list, i1_list = [], []
    for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        s0 = (slice(0, nx - dx), slice(0, ny - dy), slice(0, nz - dz))
        s1 = (slice(dx, nx), slice(dy, ny), slice(dz, nz))
        m = active[s0] & active[s1]
        i0_list.append(idx_map[s0][m])
        i1_list.append(idx_map[s1][m])
    pair_i0 = np.concatenate(i0_list).astype(np.int32)
    pair_i1 = np.concatenate(i1_list).astype(np.int32)

    cxy = np.asarray(center_xy, dtype=np.float64)
    z_lo, z_hi = z_band_mm
    iz_keep = np.where((zs >= z_lo) & (zs <= z_hi))[0]

    b_ci, b_fx, b_fy, b_fz, b_iz, b_ix, b_iy, b_dx, b_dy = [], [], [], [], [], [], [], [], []
    for iz in iz_keep:
        sl = active[:, :, iz]
        ixs, iys = np.where(sl)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx_i = ixs + dx
            ny_i = iys + dy
            oob = (nx_i < 0) | (nx_i >= nx) | (ny_i < 0) | (ny_i >= ny)
            is_air = np.zeros(len(ixs), dtype=bool)
            inb = ~oob
            is_air[inb] = ~sl[nx_i[inb], ny_i[inb]]
            mk = oob | is_air
            if not np.any(mk):
                continue
            kx = ixs[mk]
            ky = iys[mk]
            b_ci.append(idx_map[kx, ky, iz])
            b_fx.append(xs[kx].astype(np.float64) + 0.5 * dx * spacing_mm)
            b_fy.append(ys[ky].astype(np.float64) + 0.5 * dy * spacing_mm)
            b_fz.append(np.full(len(kx), float(zs[iz]), dtype=np.float64))
            b_iz.append(np.full(len(kx), int(iz), dtype=np.int32))
            b_ix.append(kx.astype(np.int32))
            b_iy.append(ky.astype(np.int32))
            b_dx.append(np.full(len(kx), dx, dtype=np.int8))
            b_dy.append(np.full(len(kx), dy, dtype=np.int8))

    bnd_fx = np.concatenate(b_fx)
    bnd_fy = np.concatenate(b_fy)
    bnd_fz = np.concatenate(b_fz)
    dx_c = bnd_fx - cxy[0]
    dy_c = bnd_fy - cxy[1]
    bnd_theta = np.arctan2(dy_c, dx_c)
    bnd_r = np.hypot(dx_c, dy_c)

    return FVM3DGrid(
        vol=vol, xs=xs, ys=ys, zs=zs, iz_belt=iz_belt,
        spacing_mm=spacing_mm, h_m=h_m, center_xy=cxy,
        idx_map=idx_map, act_labels=act_labels, act_xyz=act_xyz, n_act=n_act,
        pair_i0=pair_i0, pair_i1=pair_i1,
        bnd_ci=np.concatenate(b_ci).astype(np.int32),
        bnd_fx=bnd_fx, bnd_fy=bnd_fy, bnd_fz=bnd_fz,
        bnd_theta=bnd_theta, bnd_r=bnd_r,
        bnd_iz=np.concatenate(b_iz),
        bnd_ix=np.concatenate(b_ix),
        bnd_iy=np.concatenate(b_iy),
        bnd_dx=np.concatenate(b_dx),
        bnd_dy=np.concatenate(b_dy),
    )


# ---------------------------------------------------------------------------
# Smooth Gaussian surface-weighted Robin patches (C^inf jitter-safe!)
# ---------------------------------------------------------------------------

def build_smooth_electrodes(
    grid: FVM3DGrid,
    el_thetas_rad: Sequence[float],
    el_zs_mm: Sequence[float],
    sigma_t_mm: float = 5.0,
    sigma_z_mm: float = 5.0,
    a_elec_m2: float = 1.0e-4,
    cutoff_sigma: float = 4.5,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """Build smooth Gaussian surface-weighted Robin electrode patches.

    For each electrode l at (theta_l, z_l):
      w_{l,f} = exp(-0.5 * ((r_f * wrap(theta_f - theta_l) / sigma_t)^2 + ((z_f - z_l) / sigma_z)^2))
      A_{l,f} = a_elec_m2 * w_{l,f} / sum_f(w_{l,f})

    Returns:
      patches: list of L tuples (cell_indices, areas_m2)
      info: diagnostic summary (max fraction of face area, overlap check, FWHM)
    """
    L = len(el_thetas_rad)
    assert len(el_zs_mm) == L
    face_area = grid.h_m ** 2
    inv_st2 = 1.0 / (sigma_t_mm ** 2)
    inv_sz2 = 1.0 / (sigma_z_mm ** 2)
    cut2 = cutoff_sigma ** 2

    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    tot_face_frac = np.zeros(len(grid.bnd_ci), dtype=np.float64)
    n_supp: List[int] = []
    max_single_frac = 0.0
    centers_xyz = []

    for l in range(L):
        th_l = float(el_thetas_rad[l])
        z_l = float(el_zs_mm[l])
        dth = np.angle(np.exp(1j * (grid.bnd_theta - th_l)))
        ds_t = grid.bnd_r * dth
        ds_z = grid.bnd_fz - z_l
        d2 = (ds_t ** 2) * inv_st2 + (ds_z ** 2) * inv_sz2
        mk = d2 <= cut2
        if not np.any(mk):
            raise ValueError(f"Electrode {l} at (th={np.rad2deg(th_l):.1f}, z={z_l:.1f}) found 0 boundary faces!")
        w = np.exp(-0.5 * d2[mk])
        w_sum = float(w.sum())
        areas = a_elec_m2 * (w / w_sum)
        # Aggregate duplicate faces belonging to the same voxel (corner voxels have 2 exposed faces!)
        cis_raw = grid.bnd_ci[mk]
        # Keeping per-face or summing per voxel is mathematically identical for Robin BC
        tot_face_frac[mk] += areas / face_area
        max_single_frac = max(max_single_frac, float(areas.max() / face_area))
        patches.append((cis_raw.astype(np.int32), areas.astype(np.float64)))
        n_supp.append(int(mk.sum()))
        cx = float(np.sum(w * grid.bnd_fx[mk]) / w_sum)
        cy = float(np.sum(w * grid.bnd_fy[mk]) / w_sum)
        cz = float(np.sum(w * grid.bnd_fz[mk]) / w_sum)
        centers_xyz.append([round(cx, 2), round(cy, 2), round(cz, 2)])

    info = {
        "kernel": "gaussian_surface_weighted_robin",
        "sigma_t_mm": sigma_t_mm,
        "sigma_z_mm": sigma_z_mm,
        "fwhm_t_mm": round(2.35482 * sigma_t_mm, 2),
        "fwhm_z_mm": round(2.35482 * sigma_z_mm, 2),
        "a_elec_cm2": round(a_elec_m2 * 1e4, 3),
        "cutoff_sigma": cutoff_sigma,
        "n_faces_min_max": [min(n_supp), max(n_supp)],
        "max_single_face_frac": round(max_single_frac, 4),
        "max_total_face_frac": round(float(tot_face_frac.max()), 4),
        "centers_xyz_mm": centers_xyz,
    }
    return patches, info


def build_discrete_belt_patches_parity(
    grid: FVM3DGrid,
    z_indices: Sequence[int],
    L: int = 16,
    elec_half_deg: float = 5.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Exact match to stage3b_explore_3d.place_belt_electrodes_3d for real parity check."""
    face_area = grid.h_m ** 2
    iz_set = set(int(z) for z in z_indices)
    in_z = np.array([int(z) in iz_set for z in grid.bnd_iz], dtype=bool)
    th_deg = np.rad2deg(grid.bnd_theta) % 360.0
    used = set()
    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    for l in range(L):
        th_c = l * 22.5
        dth = np.abs(((th_deg - th_c + 180.0) % 360.0) - 180.0)
        cand = np.where(in_z & (dth <= elec_half_deg))[0]
        cis, areas = [], []
        for fi in cand:
            key = (int(grid.bnd_ix[fi]), int(grid.bnd_iy[fi]), int(grid.bnd_iz[fi]), int(grid.bnd_dx[fi]), int(grid.bnd_dy[fi]))
            if key not in used:
                used.add(key)
                cis.append(int(grid.bnd_ci[fi]))
                areas.append(face_area)
        patches.append((np.asarray(cis, dtype=np.int32), np.asarray(areas, dtype=np.float64)))
    return patches


# ---------------------------------------------------------------------------
# Complex-symmetric 3D FVM-CEM matrix assembly
# ---------------------------------------------------------------------------

def assemble_fvm_cem_complex(
    grid: FVM3DGrid,
    gamma_act: np.ndarray,
    elec_patches: Sequence[Tuple[np.ndarray, np.ndarray]],
    z_l: complex | Sequence[complex],
    dtype=np.complex128,
) -> sp.csr_matrix:
    """Assemble complex-symmetric (N_act + L) x (N_act + L) FVM-CEM system A = A^T."""
    n_act = grid.n_act
    h_m = grid.h_m
    L = len(elec_patches)
    gam = np.asarray(gamma_act, dtype=dtype)

    if np.ndim(z_l) == 0:
        z_vec = np.full(L, z_l, dtype=dtype)
    else:
        z_vec = np.asarray(z_l, dtype=dtype)
        assert len(z_vec) == L

    i0 = grid.pair_i0
    i1 = grid.pair_i1
    g0 = gam[i0]
    g1 = gam[i1]
    g_face = (2.0 * g0 * g1 / (g0 + g1)) * h_m

    diag = np.zeros(n_act, dtype=dtype)
    np.add.at(diag, i0, g_face)
    np.add.at(diag, i1, g_face)

    r_ex, c_ex, v_ex = [], [], []
    u_diag = np.zeros(L, dtype=dtype)
    for l, (cis, areas) in enumerate(elec_patches):
        u_idx = n_act + l
        ge = areas / (z_vec[l] + 0.5 * h_m / gam[cis])
        np.add.at(diag, cis, ge)
        u_diag[l] = ge.sum()
        u_arr = np.full(len(cis), u_idx, dtype=np.int32)
        r_ex.extend([cis, u_arr])
        c_ex.extend([u_arr, cis])
        v_ex.extend([-ge, -ge])

    el_range = np.arange(n_act, n_act + L, dtype=np.int32)
    # Real positive gauge fix alpha * 1_U 1_U^T / L preserves A = A^T and enforces sum(U_l) = 0
    alpha = 10.0 * float(np.real(u_diag).mean())
    gu_r = np.repeat(el_range, L)
    gu_c = np.tile(el_range, L)
    gu_v = np.full(L * L, alpha / L, dtype=dtype)

    rows = np.concatenate([i0, i1, np.arange(n_act, dtype=np.int32), el_range] + r_ex + [gu_r])
    cols = np.concatenate([i1, i0, np.arange(n_act, dtype=np.int32), el_range] + c_ex + [gu_c])
    vals = np.concatenate([-g_face, -g_face, diag, u_diag] + v_ex + [gu_v])
    dim = n_act + L
    A = sp.csr_matrix((vals, (rows, cols)), shape=(dim, dim), dtype=dtype)
    A.sum_duplicates()
    return A


# ---------------------------------------------------------------------------
# Numba-accelerated Complex-Symmetric SSOR Preconditioner (preserves A = A^T!)
# ---------------------------------------------------------------------------

@nb.njit(cache=False)
def _ssor_split_csr(indptr, indices, data, n):
    """Extract strict lower (L), diagonal (D), and strict upper (U) CSR pointers."""
    d_vals = np.zeros(n, dtype=data.dtype)
    diag_pos = np.empty(n, dtype=np.int32)
    for i in range(n):
        dp = -1
        for p in range(indptr[i], indptr[i + 1]):
            j = indices[p]
            if j == i:
                d_vals[i] = data[p]
                dp = p
                break
        diag_pos[i] = dp
    return d_vals, diag_pos


@nb.njit(cache=False)
def _ssor_apply_complex(indptr, indices, data, diag_pos, d_vals, omega, r, out):
    """Symmetric SOR solve: (D/w + L) (D/w)^-1 (D/w + U) out = r (exact A=A^T sym!)."""
    n = len(r)
    y = np.empty(n, dtype=r.dtype)
    inv_dw = omega / d_vals
    # Forward sweep: (D/w + L) y = r
    for i in range(n):
        s = r[i]
        dp = diag_pos[i]
        for p in range(indptr[i], dp):
            s -= data[p] * y[indices[p]]
        y[i] = s * inv_dw[i]
    # Scale by D/w
    # Backward sweep: (D/w + U) out = (D/w) y  =>  out_i = y_i - (w/d_i) * sum_{j>i} A_ij out_j
    for i in range(n - 1, -1, -1):
        s = 0.0 + 0.0j
        dp = diag_pos[i]
        for p in range(dp + 1, indptr[i + 1]):
            s += data[p] * out[indices[p]]
        out[i] = y[i] - s * inv_dw[i]
    # Note: overall scalar factor (2 - w) drops out in Krylov subspace!


@nb.njit(cache=False)
def _ssor_apply_real(indptr, indices, data, diag_pos, d_vals, omega, r, out):
    n = len(r)
    y = np.empty(n, dtype=r.dtype)
    inv_dw = omega / d_vals
    for i in range(n):
        s = r[i]
        dp = diag_pos[i]
        for p in range(indptr[i], dp):
            s -= data[p] * y[indices[p]]
        y[i] = s * inv_dw[i]
    for i in range(n - 1, -1, -1):
        s = 0.0
        dp = diag_pos[i]
        for p in range(dp + 1, indptr[i + 1]):
            s += data[p] * out[indices[p]]
        out[i] = y[i] - s * inv_dw[i]


def make_ssor_precond(A: sp.csr_matrix, omega: float = 1.2) -> Callable[[np.ndarray], np.ndarray]:
    A.sort_indices()
    n = A.shape[0]
    indptr = A.indptr.astype(np.int32, copy=False)
    indices = A.indices.astype(np.int32, copy=False)
    data = A.data
    d_vals, diag_pos = _ssor_split_csr(indptr, indices, data, n)
    is_cplx = np.iscomplexobj(data)

    def _apply(r: np.ndarray) -> np.ndarray:
        out = np.empty(n, dtype=data.dtype)
        if is_cplx:
            _ssor_apply_complex(indptr, indices, data, diag_pos, d_vals, omega, r.astype(data.dtype, copy=False), out)
        else:
            _ssor_apply_real(indptr, indices, data, diag_pos, d_vals, omega, r.astype(data.dtype, copy=False), out)
        return out

    return _apply


# ---------------------------------------------------------------------------
# Fused parallel Numba SSOR-COCG (all 16 electrodes on prange — ~5-8x faster!)
# ---------------------------------------------------------------------------

@nb.njit(cache=False)
def _csr_matvec_c(indptr, indices, data, x, y):
    n = len(x)
    for i in range(n):
        s = 0.0 + 0.0j
        for p in range(indptr[i], indptr[i + 1]):
            s += data[p] * x[indices[p]]
        y[i] = s


@nb.njit(cache=False)
def _ssor_cocg_single_c(indptr, indices, data, diag_pos, d_vals, omega, b, x, rtol, maxiter):
    n = len(b)
    inv_dw = omega / d_vals
    bnorm2 = 0.0
    for i in range(n):
        bnorm2 += b[i].real * b[i].real + b[i].imag * b[i].imag
    bnorm = np.sqrt(bnorm2)
    if bnorm == 0.0:
        return 0, 0.0, 0

    r = np.empty(n, dtype=np.complex128)
    z = np.empty(n, dtype=np.complex128)
    y = np.empty(n, dtype=np.complex128)
    p = np.empty(n, dtype=np.complex128)
    q = np.empty(n, dtype=np.complex128)

    _csr_matvec_c(indptr, indices, data, x, q)
    rnorm2 = 0.0
    for i in range(n):
        ri = b[i] - q[i]
        r[i] = ri
        rnorm2 += ri.real * ri.real + ri.imag * ri.imag
    if np.sqrt(rnorm2) <= rtol * bnorm:
        return 0, np.sqrt(rnorm2) / bnorm, 0

    # z = SSOR(r)
    for i in range(n):
        s = r[i]
        dp = diag_pos[i]
        for idx_p in range(indptr[i], dp):
            s -= data[idx_p] * y[indices[idx_p]]
        y[i] = s * inv_dw[i]
    for i in range(n - 1, -1, -1):
        s = 0.0 + 0.0j
        dp = diag_pos[i]
        for idx_p in range(dp + 1, indptr[i + 1]):
            s += data[idx_p] * z[indices[idx_p]]
        z[i] = y[i] - s * inv_dw[i]

    rho = 0.0 + 0.0j
    for i in range(n):
        p[i] = z[i]
        rho += r[i] * z[i]  # BILINEAR x^T y (no conj!)
    if abs(rho) == 0.0:
        return 0, np.sqrt(rnorm2) / bnorm, -2

    target2 = (rtol * bnorm) ** 2
    for k in range(1, maxiter + 1):
        _csr_matvec_c(indptr, indices, data, p, q)
        denom = 0.0 + 0.0j
        for i in range(n):
            denom += p[i] * q[i]  # BILINEAR
        if abs(denom) < 1e-300:
            return k, np.sqrt(rnorm2) / bnorm, -3
        alpha = rho / denom
        rnorm2 = 0.0
        for i in range(n):
            x[i] += alpha * p[i]
            ri = r[i] - alpha * q[i]
            r[i] = ri
            rnorm2 += ri.real * ri.real + ri.imag * ri.imag
        if rnorm2 <= target2:
            # Verify true residual
            _csr_matvec_c(indptr, indices, data, x, q)
            rt2 = 0.0
            for i in range(n):
                di = b[i] - q[i]
                rt2 += di.real * di.real + di.imag * di.imag
            rt_rel = np.sqrt(rt2) / bnorm
            if rt_rel <= rtol * 1.05:
                return k, rt_rel, 0
            for i in range(n):
                r[i] = b[i] - q[i]
            rnorm2 = rt2

        # z = SSOR(r)
        for i in range(n):
            s = r[i]
            dp = diag_pos[i]
            for idx_p in range(indptr[i], dp):
                s -= data[idx_p] * y[indices[idx_p]]
            y[i] = s * inv_dw[i]
        for i in range(n - 1, -1, -1):
            s = 0.0 + 0.0j
            dp = diag_pos[i]
            for idx_p in range(dp + 1, indptr[i + 1]):
                s += data[idx_p] * z[indices[idx_p]]
            z[i] = y[i] - s * inv_dw[i]

        rho_new = 0.0 + 0.0j
        for i in range(n):
            rho_new += r[i] * z[i]
        if abs(rho) < 1e-300:
            return k, np.sqrt(rnorm2) / bnorm, -4
        beta = rho_new / rho
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        rho = rho_new

    _csr_matvec_c(indptr, indices, data, x, q)
    rt2 = 0.0
    for i in range(n):
        di = b[i] - q[i]
        rt2 += di.real * di.real + di.imag * di.imag
    return maxiter, np.sqrt(rt2) / bnorm, -1


@nb.njit(parallel=True, cache=False)
def _ssor_cocg_batch_c(indptr, indices, data, diag_pos, d_vals, omega, B, X, rtol, maxiter):
    L = B.shape[0]
    iters_arr = np.zeros(L, dtype=np.int32)
    res_arr = np.zeros(L, dtype=np.float64)
    info_arr = np.zeros(L, dtype=np.int32)
    for a in nb.prange(L):
        it, res, inf = _ssor_cocg_single_c(
            indptr, indices, data, diag_pos, d_vals, omega, B[a], X[a], rtol, maxiter
        )
        iters_arr[a] = it
        res_arr[a] = res
        info_arr[a] = inf
    return iters_arr, res_arr, info_arr


def solve_ssor_cocg_fast(
    A: sp.csr_matrix,
    n_act: int,
    L: int = 16,
    omega: float = 1.4,
    x0_mat: Optional[np.ndarray] = None,
    rtol: float = 1e-10,
    maxiter: int = 2500,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Parallel fused Numba SSOR-COCG across all L electrodes (complex128, A = A^T)."""
    t0 = time.perf_counter()
    A.sort_indices()
    dim = n_act + L
    indptr = A.indptr.astype(np.int32, copy=False)
    indices = A.indices.astype(np.int32, copy=False)
    data = A.data.astype(np.complex128, copy=False)
    d_vals, diag_pos = _ssor_split_csr(indptr, indices, data, dim)

    B = np.zeros((L, dim), dtype=np.complex128)
    for a in range(L):
        B[a, n_act:n_act + L] = -1.0 / L
        B[a, n_act + a] += 1.0
    if x0_mat is None:
        X = np.zeros((L, dim), dtype=np.complex128)
    else:
        X = np.ascontiguousarray(x0_mat.T, dtype=np.complex128)

    iters_arr, res_arr, info_arr = _ssor_cocg_batch_c(
        indptr, indices, data, diag_pos, d_vals, float(omega), B, X, float(rtol), int(maxiter)
    )
    if np.any(info_arr != 0):
        raise RuntimeError(f"ssor_cocg_fast failed: info={info_arr.tolist()}, iters={iters_arr.tolist()}, res={res_arr.tolist()}")

    X_sol = np.ascontiguousarray(X.T)
    U_mat = X_sol[n_act:n_act + L, :].copy()
    max_gauge = float(np.max(np.abs(U_mat.sum(axis=0))))
    recip_err = float(np.max(np.abs(U_mat - U_mat.T)) / max(float(np.max(np.abs(U_mat))), 1e-30))
    # Conservation check on U block (flux sum = 0)
    res_all = A @ X_sol
    max_cons = float(np.max(np.abs(res_all[n_act:n_act + L, :].sum(axis=0))))
    dt = time.perf_counter() - t0
    return U_mat, X_sol, {
        "method": f"ssor_cocg_fast(w={omega:.2f})",
        "solve_time_s": round(dt, 3),
        "tot_iters": int(iters_arr.sum()),
        "max_iters": int(iters_arr.max()),
        "max_rel_res": float(res_arr.max()),
        "recip_err": recip_err,
        "gauge_err": max_gauge,
        "conservation_err": max_cons,
    }


# ---------------------------------------------------------------------------
# Complex-symmetric Krylov solvers (NO Hermitian cg!)
# ---------------------------------------------------------------------------

def solve_cocg(
    A: sp.csr_matrix,
    b: np.ndarray,
    x0: Optional[np.ndarray] = None,
    M_apply: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    rtol: float = 1e-10,
    maxiter: int = 3000,
    timeout_s: float = 60.0,
) -> Tuple[np.ndarray, int, float, int]:
    """Conjugate Orthogonal CG (bilinear inner product x^T y) for complex-symmetric A = A^T."""
    ts = time.perf_counter()
    dtype = A.dtype
    b = np.asarray(b, dtype=dtype)
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return np.zeros_like(b), 0, 0.0, 0
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=dtype, copy=True)
    r = b - A @ x
    rnorm = float(np.linalg.norm(r))
    if rnorm <= rtol * bnorm:
        return x, 0, rnorm / bnorm, 0
    z = r.copy() if M_apply is None else M_apply(r)
    p = z.copy()
    rho = np.dot(r, z)  # BILINEAR (no conjugation!)
    if abs(rho) == 0.0:
        return x, 0, rnorm / bnorm, -2

    target = rtol * bnorm
    for k in range(1, maxiter + 1):
        q = A @ p
        denom = np.dot(p, q)  # BILINEAR (no conjugation!)
        if abs(denom) < 1e-300:
            return x, k, float(np.linalg.norm(r)) / bnorm, -3
        alpha = rho / denom
        x += alpha * p
        r -= alpha * q
        rnorm = float(np.linalg.norm(r))
        if rnorm <= target:
            # Verify true residual once to guard drift
            r_true = b - A @ x
            rt_rel = float(np.linalg.norm(r_true)) / bnorm
            if rt_rel <= rtol * 1.05:
                return x, k, rt_rel, 0
            r = r_true
        if (k & 31) == 0 and (time.perf_counter() - ts) > timeout_s:
            return x, k, rnorm / bnorm, -99
        z = r.copy() if M_apply is None else M_apply(r)
        rho_new = np.dot(r, z)
        if abs(rho) < 1e-300:
            return x, k, rnorm / bnorm, -4
        beta = rho_new / rho
        p = z + beta * p
        rho = rho_new

    rt_rel = float(np.linalg.norm(b - A @ x)) / bnorm
    return x, maxiter, rt_rel, -1


def solve_all_electrodes(
    A: sp.csr_matrix,
    n_act: int,
    L: int = 16,
    method: str = "ssor_cocg",
    omega: float = 1.2,
    x0_mat: Optional[np.ndarray] = None,
    rtol: float = 1e-10,
    maxiter: int = 3000,
    timeout_s: float = 60.0,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Solve all L electrode basis vectors I_l = delta_{la} - 1/L (sum I = 0)."""
    dim = n_act + L
    dtype = A.dtype
    U_mat = np.zeros((L, L), dtype=dtype)
    X_sol = np.zeros((dim, L), dtype=dtype)
    t0 = time.perf_counter()

    if method == "ssor_cocg":
        M_apply = make_ssor_precond(A, omega=omega)
    elif method == "jacobi_cocg":
        inv_d = 1.0 / A.diagonal()
        M_apply = lambda v: v * inv_d
    elif method in ("jacobi_bicgstab", "jacobi_gmres"):
        inv_d = 1.0 / A.diagonal()
        M_op = spla.LinearOperator((dim, dim), matvec=lambda v: v * inv_d, dtype=dtype)
        M_apply = None
    elif method == "ssor_bicgstab":
        M_fn = make_ssor_precond(A, omega=omega)
        M_op = spla.LinearOperator((dim, dim), matvec=M_fn, dtype=dtype)
        M_apply = None
    else:
        raise ValueError(f"Unknown solver method: {method}")

    max_iters = 0
    tot_iters = 0
    max_res = 0.0
    max_gauge = 0.0
    max_cons = 0.0

    for a in range(L):
        rhs = np.zeros(dim, dtype=dtype)
        rhs[n_act:n_act + L] = -1.0 / L
        rhs[n_act + a] += 1.0
        x0 = None if x0_mat is None else x0_mat[:, a]

        if method in ("ssor_cocg", "jacobi_cocg"):
            sol, iters, rel_res, info = solve_cocg(
                A, rhs, x0=x0, M_apply=M_apply, rtol=rtol, maxiter=maxiter, timeout_s=timeout_s
            )
            if info != 0:
                raise RuntimeError(f"{method} failed elec {a}: info={info}, iters={iters}, rel_res={rel_res:.2e}")
        elif method in ("jacobi_bicgstab", "ssor_bicgstab"):
            cnt = [0]
            ts = time.perf_counter()
            def _cb(_):
                cnt[0] += 1
                if (cnt[0] & 15) == 0 and (time.perf_counter() - ts) > timeout_s:
                    raise TimeoutError(f"{method} elec {a} exceeded {timeout_s}s")
            sol, info = spla.bicgstab(A, rhs, x0=x0, rtol=rtol, atol=0.0, maxiter=maxiter, M=M_op, callback=_cb)
            iters = cnt[0]
            rel_res = float(np.linalg.norm(rhs - A @ sol) / np.linalg.norm(rhs))
            if info != 0:
                raise RuntimeError(f"{method} failed elec {a}: info={info}, iters={iters}, rel_res={rel_res:.2e}")
        elif method == "jacobi_gmres":
            cnt = [0]
            ts = time.perf_counter()
            def _cb(_):
                cnt[0] += 1
                if (cnt[0] & 31) == 0 and (time.perf_counter() - ts) > timeout_s:
                    raise TimeoutError(f"{method} elec {a} exceeded {timeout_s}s")
            sol, info = spla.gmres(A, rhs, x0=x0, restart=50, rtol=rtol, atol=0.0, maxiter=maxiter, M=M_op, callback=_cb, callback_type="legacy")
            iters = cnt[0]
            rel_res = float(np.linalg.norm(rhs - A @ sol) / np.linalg.norm(rhs))
            if info != 0:
                raise RuntimeError(f"{method} failed elec {a}: info={info}, iters={iters}, rel_res={rel_res:.2e}")

        X_sol[:, a] = sol
        U_mat[:, a] = sol[n_act:n_act + L]
        max_iters = max(max_iters, iters)
        tot_iters += iters
        max_res = max(max_res, rel_res)
        max_gauge = max(max_gauge, float(abs(U_mat[:, a].sum())))
        # Current conservation check on PDE block (sum of electrode boundary fluxes = sum_l I_l = 0)
        res_u = (A @ sol)[n_act:n_act + L]
        max_cons = max(max_cons, float(abs(res_u.sum())))

    dt = time.perf_counter() - t0
    recip_err = float(np.max(np.abs(U_mat - U_mat.T)) / max(float(np.max(np.abs(U_mat))), 1e-30))
    return U_mat, X_sol, {
        "method": method,
        "solve_time_s": round(dt, 3),
        "tot_iters": int(tot_iters),
        "max_iters": int(max_iters),
        "max_rel_res": float(max_res),
        "recip_err": recip_err,
        "gauge_err": float(max_gauge),
        "conservation_err": float(max_cons),
    }


def check_symmetry(A: sp.csr_matrix) -> float:
    diff = (A - A.T)
    if diff.nnz == 0:
        return 0.0
    return float(np.max(np.abs(diff.data)) / max(float(np.max(np.abs(A.data))), 1e-30))


def compute_fd_metrics(
    v1h: np.ndarray,
    v2h: np.ndarray,
    v1l: np.ndarray,
    v2l: np.ndarray,
) -> Dict[str, float]:
    """Compute exact Stage 3B fdEIT metrics using src.features.calibrate_ci_complex."""
    n1 = float(np.linalg.norm(v1h))
    n2 = float(np.linalg.norm(v2h))
    dv1 = v1l - v1h
    dv2 = v2l - v2h
    ac = complex(np.vdot(v1h, v2h) / np.vdot(v1h, v1h))
    ddv_fd_w = dv2 - ac * dv1
    cal = calibrate_ci_complex(v1l, v2l, v1h, v2h)
    ddv_fd_c = cal["ddv_fd_c"]
    cal_h = calibrate_ci_complex(v1h, v2h, v1h, v2h)
    bg_res_c = float(np.linalg.norm(cal_h["ddv_fd_c"])) / n2

    proj_21 = complex(np.vdot(dv1, dv2) / max(float(np.real(np.vdot(dv1, dv1))), 1e-30))
    fd_c_rel = float(np.linalg.norm(ddv_fd_c)) / n2
    fd_w_rel = float(np.linalg.norm(ddv_fd_w)) / n2
    td10_rel = float(np.linalg.norm(dv1)) / n1
    td100_rel = float(np.linalg.norm(dv2)) / n2
    snr_0db = -20.0 * np.log10(max(fd_c_rel, 1e-15))
    return {
        "td_10k_pct": 100.0 * td10_rel,
        "td_100k_pct": 100.0 * td100_rel,
        "fdW_sub_pct": 100.0 * fd_w_rel,
        "fdC_sub_pct": 100.0 * fd_c_rel,
        "bg_res_c_pct": 100.0 * bg_res_c,
        "amp_ratio": float(np.linalg.norm(dv2) / max(float(np.linalg.norm(dv1)), 1e-30)),
        "phase_deg": float(np.degrees(np.angle(proj_21))),
        "proj_21_re": float(np.real(proj_21)),
        "proj_21_im": float(np.imag(proj_21)),
        "snr_0db_dB": float(snr_0db),
        "snr_10db_dB": float(snr_0db + 10.0),
    }


def make_sphere_mask_brain(grid: FVM3DGrid, center_mm: Sequence[float], diameter_mm: float) -> np.ndarray:
    """Boolean mask on active voxels for sphere strictly inside GM/WM (labels 5, 6)."""
    r_mm = 0.5 * diameter_mm
    c = np.asarray(center_mm, dtype=np.float64)
    d2 = np.sum((grid.act_xyz - c[None, :]) ** 2, axis=1)
    return (d2 <= r_mm * r_mm) & (grid.act_labels >= 5)


def get_rss_mb() -> float:
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024.0
    return 0.0
