"""Complex-symmetric 3D cell-centered FVM-CEM solver and Geselowitz/MW-Born sensitivity helpers.

Promoted from verified read-only audit scripts in:
  - `eit_audit/stage3b_explore_fdeit3d/scripts/fvm3d_complex.py`
  - `eit_audit/stage3b_explore_comp3d/scripts/comp3d_common.py`
  - `eit_audit/stage3c_cross_subj_loc3d/scripts/stage3c_common.py`
  - `eit_audit/stage3c_loc_stress/scripts/loc_stress_common.py`

Physics & numerical invariants:
  - Admittivity: gamma(w) = sigma(w) + j * w * eps0 * eps_r(w) (`complex128`).
  - System matrix `A` is complex-symmetric NON-Hermitian (`A = A^T != A^H`).
    NEVER apply Hermitian `scipy.sparse.linalg.cg` or `A^H` / `C^H` to complex `A`.
  - SSOR-COCG uses the bilinear inner product `x^T y` (no conjugation) so complex
    reciprocity is preserved to solver tolerance.
  - `numba` is strictly optional; when absent (e.g., lean local `.venv_eit/`), an exact
    pure-NumPy/SciPy SSOR-COCG fallback is used automatically.

Honest scope & dielectric caveat labels (see `configs/dielectric_params.json`):
  - WWU DUNEuro `3888381` is a single 49 y male MRI (`odc-by`); `+Y/-Y` L/R chirality
    remains `UNVERIFIED` without an MRI header.
  - Clotted blood `eps_r` digitization (`Yang 2016`) is `APPROX_DIGITIZED` /
    `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`.
  - `glioblastoma` and `vasogenic_edema` dual-frequency brackets remain
    `NEEDS_MANUAL_CITATION_CHECK` / `PARAMETRIC_MIXING_BRACKET`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.features import calibrate_ci_complex
from src.protocols import (
    build_excitation_protocol,
    extract_protocol_voltages_from_basis,
)

try:
    import numba as nb

    HAS_NUMBA = True
except ImportError:  # pragma: no cover - optional accelerator
    nb = None  # type: ignore[assignment]
    HAS_NUMBA = False

logger = logging.getLogger(__name__)

EPS0 = 8.8541878128e-12
Z_BELT_DEFAULT_MM = 56.0
DEFAULT_OMEGA = 1.55
DEFAULT_RTOL = 1e-10
FALLBACK_RTOL = 1e-9


# ---------------------------------------------------------------------------
# Dielectric & electrode-ring geometry helpers
# ---------------------------------------------------------------------------


def admittivity(
    sigma: float | np.ndarray,
    eps_r: float | np.ndarray,
    freq_hz: float,
    eps0: float = EPS0,
) -> np.ndarray | complex:
    """Compute complex admittivity `gamma = sigma + j * 2*pi*f * eps0 * eps_r` (`complex128`)."""
    omega = 2.0 * np.pi * float(freq_hz)
    return np.asarray(sigma, dtype=np.float64) + 1j * (
        omega * float(eps0) * np.asarray(eps_r, dtype=np.float64)
    )


def make_g2a_coords(
    n_el: int = 16,
    z_lower_mm: float = 44.0,
    z_upper_mm: float = 68.0,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return `(theta_rad, z_mm, label)` for staggered 2-ring `G2a` (`z=44/68 mm`, `8+8`).

    Even electrodes sit on `z_lower_mm` and odd electrodes on `z_upper_mm`, turning
    odd-skip protocols (`skip5_d6`, `opp_unique_d8`) cross-ring.

    NOTE: On WWU DUNEuro `3888381`, `+Y/-Y` left/right chirality is `UNVERIFIED`
    without an MRI header.
    """
    if n_el < 4 or n_el % 2 != 0:
        raise ValueError(f"n_el must be an even integer >= 4, got {n_el}")
    th = np.arange(n_el, dtype=np.float64) * (2.0 * np.pi / n_el)
    zs = np.array(
        [float(z_lower_mm) if i % 2 == 0 else float(z_upper_mm) for i in range(n_el)],
        dtype=np.float64,
    )
    dz = float(z_upper_mm) - float(z_lower_mm)
    half = n_el // 2
    label = f"2-ring {half}+{half} z={z_lower_mm:.0f}/{z_upper_mm:.0f}mm (dz={dz:.0f}mm)"
    return th, zs, label


def make_ring_coords(
    name: str = "G2a",
    n_el: int = 16,
    z_belt_mm: float = Z_BELT_DEFAULT_MM,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return `(theta_rad, z_mm, label)` for named ring layouts (`G1`, `G2a`, `G2b`).

    NOTE: On WWU DUNEuro `3888381`, `+Y/-Y` left/right chirality is `UNVERIFIED`.
    """
    if name == "G1":
        th = np.arange(n_el, dtype=np.float64) * (2.0 * np.pi / n_el)
        return th, np.full(n_el, float(z_belt_mm), dtype=np.float64), f"1-ring z={z_belt_mm:.0f}mm"
    if name == "G2a":
        return make_g2a_coords(n_el=n_el, z_lower_mm=z_belt_mm - 12.0, z_upper_mm=z_belt_mm + 12.0)
    if name == "G2b":
        return make_g2a_coords(n_el=n_el, z_lower_mm=z_belt_mm - 20.0, z_upper_mm=z_belt_mm + 20.0)
    raise ValueError(f"Unknown ring geometry {name!r}; expected 'G1', 'G2a', or 'G2b'")


def build_protocols(
    names: Sequence[str] = ("opp_unique_d8", "skip5_d6"),
    n_el: int = 16,
) -> Dict[str, Tuple]:
    """Build dict mapping protocol names to `src.protocols.build_excitation_protocol` tuples."""
    return {name: build_excitation_protocol(name, n_el=n_el) for name in names}


def extract_all_protocols(U_mat: np.ndarray, protos: Dict[str, Tuple]) -> Dict[str, np.ndarray]:
    """Extract bipolar voltages from `U_mat[meas_el, src_el]` using `src.protocols`."""
    E = U_mat.T  # src.protocols expects E[src, meas_el]
    out: Dict[str, np.ndarray] = {}
    for name, plist in protos.items():
        if len(plist) == 1:
            out[name] = extract_protocol_voltages_from_basis(E, plist[0])
        else:
            out[name] = np.concatenate(
                [extract_protocol_voltages_from_basis(E, p) for p in plist]
            )
    return out


def compute_fd_metrics(
    v1h: np.ndarray,
    v2h: np.ndarray,
    v1l: np.ndarray,
    v2l: np.ndarray,
) -> Dict[str, float]:
    """Compute dual-frequency fdEIT contrast/phase/SNR metrics via `src.features.calibrate_ci_complex`."""
    n1 = float(np.linalg.norm(v1h))
    n2 = float(np.linalg.norm(v2h))
    dv1 = np.asarray(v1l, dtype=np.complex128) - np.asarray(v1h, dtype=np.complex128)
    dv2 = np.asarray(v2l, dtype=np.complex128) - np.asarray(v2h, dtype=np.complex128)
    ac = complex(np.vdot(v1h, v2h) / np.vdot(v1h, v1h))
    ddv_fd_w = dv2 - ac * dv1
    cal = calibrate_ci_complex(v1l, v2l, v1h, v2h)
    ddv_fd_c = cal["ddv_fd_c"]
    cal_h = calibrate_ci_complex(v1h, v2h, v1h, v2h)
    bg_res_c = float(np.linalg.norm(cal_h["ddv_fd_c"])) / max(n2, 1e-30)

    proj_21 = complex(np.vdot(dv1, dv2) / max(float(np.real(np.vdot(dv1, dv1))), 1e-30))
    fd_c_rel = float(np.linalg.norm(ddv_fd_c)) / max(n2, 1e-30)
    fd_w_rel = float(np.linalg.norm(ddv_fd_w)) / max(n2, 1e-30)
    td10_rel = float(np.linalg.norm(dv1)) / max(n1, 1e-30)
    td100_rel = float(np.linalg.norm(dv2)) / max(n2, 1e-30)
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


# ---------------------------------------------------------------------------
# 3D Cell-Centered FVM Grid & Smooth Gaussian Robin Electrode Patches
# ---------------------------------------------------------------------------


@dataclass
class FVM3DGrid:
    """Precomputed cell-centered 3D FVM topology and exposed lateral boundary faces."""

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
    act_xyz: np.ndarray       # (n_act, 3) float64 mm
    n_act: int
    pair_i0: np.ndarray       # interior face pairs (int32)
    pair_i1: np.ndarray
    bnd_ci: np.ndarray        # (n_bnd,) active cell index
    bnd_fx: np.ndarray        # (n_bnd,) face center x (mm)
    bnd_fy: np.ndarray        # (n_bnd,) face center y (mm)
    bnd_fz: np.ndarray        # (n_bnd,) face center z (mm)
    bnd_theta: np.ndarray     # (n_bnd,) atan2(fy-yc, fx-xc) rad
    bnd_r: np.ndarray         # (n_bnd,) radial distance in XY from center_xy (mm)
    bnd_iz: np.ndarray        # (n_bnd,) int32
    bnd_ix: np.ndarray        # (n_bnd,) int32
    bnd_iy: np.ndarray        # (n_bnd,) int32
    bnd_dx: np.ndarray        # (n_bnd,) int8
    bnd_dy: np.ndarray        # (n_bnd,) int8


def build_fvm_grid(
    vol: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    iz_belt: int,
    center_xy: Sequence[float],
    z_band_mm: Optional[Tuple[float, float]] = None,
) -> FVM3DGrid:
    """Build 3D FVM active-voxel connectivity and exposed lateral boundary faces.

    Label `0` is treated as exterior air; voxels with `vol > 0` are active.
    If `z_band_mm` is omitted, all z-slices are included for exposed lateral faces.
    """
    vol_arr = np.asarray(vol)
    xs_arr = np.asarray(xs, dtype=np.float64)
    ys_arr = np.asarray(ys, dtype=np.float64)
    zs_arr = np.asarray(zs, dtype=np.float64)
    nx, ny, nz = vol_arr.shape
    spacing_mm = float(xs_arr[1] - xs_arr[0])
    h_m = spacing_mm * 1e-3

    active = vol_arr > 0
    idx_map = np.full((nx, ny, nz), -1, dtype=np.int32)
    act_coords = np.argwhere(active)
    n_act = int(len(act_coords))
    if n_act == 0:
        raise ValueError("Volume contains zero active (vol > 0) voxels")
    idx_map[active] = np.arange(n_act, dtype=np.int32)
    act_labels = vol_arr[active].copy()
    act_xyz = np.column_stack(
        [
            xs_arr[act_coords[:, 0]],
            ys_arr[act_coords[:, 1]],
            zs_arr[act_coords[:, 2]],
        ]
    )

    i0_list, i1_list = [], []
    for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        s0 = (slice(0, nx - dx), slice(0, ny - dy), slice(0, nz - dz))
        s1 = (slice(dx, nx), slice(dy, ny), slice(dz, nz))
        m = active[s0] & active[s1]
        if np.any(m):
            i0_list.append(idx_map[s0][m])
            i1_list.append(idx_map[s1][m])
    pair_i0 = np.concatenate(i0_list).astype(np.int32) if i0_list else np.zeros(0, dtype=np.int32)
    pair_i1 = np.concatenate(i1_list).astype(np.int32) if i1_list else np.zeros(0, dtype=np.int32)

    cxy = np.asarray(center_xy, dtype=np.float64)
    if z_band_mm is None:
        iz_keep = np.arange(nz, dtype=np.int32)
    else:
        z_lo, z_hi = float(z_band_mm[0]), float(z_band_mm[1])
        iz_keep = np.where((zs_arr >= z_lo) & (zs_arr <= z_hi))[0].astype(np.int32)

    b_ci, b_fx, b_fy, b_fz, b_iz, b_ix, b_iy, b_dx, b_dy = [], [], [], [], [], [], [], [], []
    for iz in iz_keep:
        sl = active[:, :, iz]
        ixs, iys = np.where(sl)
        if len(ixs) == 0:
            continue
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
            b_fx.append(xs_arr[kx] + 0.5 * dx * spacing_mm)
            b_fy.append(ys_arr[ky] + 0.5 * dy * spacing_mm)
            b_fz.append(np.full(len(kx), float(zs_arr[iz]), dtype=np.float64))
            b_iz.append(np.full(len(kx), int(iz), dtype=np.int32))
            b_ix.append(kx.astype(np.int32))
            b_iy.append(ky.astype(np.int32))
            b_dx.append(np.full(len(kx), dx, dtype=np.int8))
            b_dy.append(np.full(len(kx), dy, dtype=np.int8))

    if not b_ci:
        raise ValueError("No exposed lateral boundary faces found in specified z_band_mm")

    bnd_fx = np.concatenate(b_fx)
    bnd_fy = np.concatenate(b_fy)
    bnd_fz = np.concatenate(b_fz)
    dx_c = bnd_fx - cxy[0]
    dy_c = bnd_fy - cxy[1]
    bnd_theta = np.arctan2(dy_c, dx_c)
    bnd_r = np.hypot(dx_c, dy_c)

    return FVM3DGrid(
        vol=vol_arr,
        xs=xs_arr,
        ys=ys_arr,
        zs=zs_arr,
        iz_belt=int(iz_belt),
        spacing_mm=spacing_mm,
        h_m=h_m,
        center_xy=cxy,
        idx_map=idx_map,
        act_labels=act_labels,
        act_xyz=act_xyz,
        n_act=n_act,
        pair_i0=pair_i0,
        pair_i1=pair_i1,
        bnd_ci=np.concatenate(b_ci).astype(np.int32),
        bnd_fx=bnd_fx,
        bnd_fy=bnd_fy,
        bnd_fz=bnd_fz,
        bnd_theta=bnd_theta,
        bnd_r=bnd_r,
        bnd_iz=np.concatenate(b_iz),
        bnd_ix=np.concatenate(b_ix),
        bnd_iy=np.concatenate(b_iy),
        bnd_dx=np.concatenate(b_dx),
        bnd_dy=np.concatenate(b_dy),
    )


def build_smooth_electrodes(
    grid: FVM3DGrid,
    el_thetas_rad: Sequence[float],
    el_zs_mm: Sequence[float],
    sigma_t_mm: float = 5.0,
    sigma_z_mm: float = 5.0,
    a_elec_m2: float = 1.0e-4,
    cutoff_sigma: float = 4.5,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """Build smooth C^inf Gaussian surface-weighted Robin electrode patches.

    For each electrode `l` at `(theta_l, z_l)`:
        w_{l,f} = exp(-0.5 * ((r_f * wrap(theta_f - theta_l) / sigma_t)^2
                              + ((z_f - z_l) / sigma_z)^2))
        A_{l,f} = a_elec_m2 * w_{l,f} / sum_f(w_{l,f})
    """
    L = len(el_thetas_rad)
    if len(el_zs_mm) != L:
        raise ValueError(f"len(el_zs_mm)={len(el_zs_mm)} != len(el_thetas_rad)={L}")
    face_area = grid.h_m ** 2
    inv_st2 = 1.0 / (float(sigma_t_mm) ** 2)
    inv_sz2 = 1.0 / (float(sigma_z_mm) ** 2)
    cut2 = float(cutoff_sigma) ** 2

    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    tot_face_frac = np.zeros(len(grid.bnd_ci), dtype=np.float64)
    n_supp: List[int] = []
    max_single_frac = 0.0
    centers_xyz: List[List[float]] = []

    for l in range(L):
        th_l = float(el_thetas_rad[l])
        z_l = float(el_zs_mm[l])
        dth = np.angle(np.exp(1j * (grid.bnd_theta - th_l)))
        ds_t = grid.bnd_r * dth
        ds_z = grid.bnd_fz - z_l
        d2 = (ds_t ** 2) * inv_st2 + (ds_z ** 2) * inv_sz2
        mk = d2 <= cut2
        if not np.any(mk):
            raise ValueError(
                f"Electrode {l} at (th={np.rad2deg(th_l):.1f} deg, z={z_l:.1f} mm) "
                "matched 0 boundary faces"
            )
        w = np.exp(-0.5 * d2[mk])
        w_sum = float(w.sum())
        areas = float(a_elec_m2) * (w / w_sum)
        cis_raw = grid.bnd_ci[mk]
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
        "sigma_t_mm": float(sigma_t_mm),
        "sigma_z_mm": float(sigma_z_mm),
        "fwhm_t_mm": round(2.35482 * float(sigma_t_mm), 2),
        "fwhm_z_mm": round(2.35482 * float(sigma_z_mm), 2),
        "a_elec_cm2": round(float(a_elec_m2) * 1e4, 3),
        "cutoff_sigma": float(cutoff_sigma),
        "n_faces_min_max": [min(n_supp), max(n_supp)],
        "max_single_face_frac": round(max_single_frac, 4),
        "max_total_face_frac": round(float(tot_face_frac.max()), 4),
        "centers_xyz_mm": centers_xyz,
    }
    return patches, info


def build_planar_patch_4x4_electrodes(
    grid: FVM3DGrid,
    *,
    normal_axis: str = "+y",
    pitch_mm: float = 15.0,
    center_uv_mm: Optional[Tuple[float, float]] = None,
    shift_uv_mm: Tuple[float, float] = (0.0, 0.0),
    rot_deg: float = 0.0,
    sigma_mm: float = 4.0,
    a_elec_m2: float = 1.0e-4,
    cutoff_sigma: float = 4.0,
    surf_xyz_override: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """Project a 4x4 row-major (0..15) planar electrode patch onto a real 3D skin surface.

    Uses smooth Gaussian surface-weighted Robin patches compatible with
    `assemble_fvm_cem_complex` and `solve_all_electrodes_fvm3d`.

    Args:
        grid: `FVM3DGrid` built from the real 3D anatomical volume.
        normal_axis: Outward patch side (`"+y"`, `"-y"`, `"+x"`, `"-x"`, `"+z"`, `"-z"`).
            For `"+z"` / `"-z"`, pass `surf_xyz_override=(ci, fx, fy, fz)` from exposed
            top/bottom caps since `build_fvm_grid` defaults to lateral faces.
        pitch_mm: Center-to-center spacing between adjacent electrodes in the 4x4 grid.
        center_uv_mm: Optional `(u0, v0)` patch center in tangent coordinates (mm).
            Defaults to the centroid of the selected side's surface faces.
        shift_uv_mm: Rigid tangential probe displacement `(du, dv)` in mm.
        rot_deg: In-plane probe rotation in degrees.
        sigma_mm: Gaussian Robin patch width (mm).
        a_elec_m2: Nominal contact area per electrode (m^2).
        cutoff_sigma: Truncation radius in units of `sigma_mm`.
        surf_xyz_override: Optional `(bnd_ci, bnd_fx, bnd_fy, bnd_fz)` surface pool.
    """
    axis_defs = {
        "+y": (0, 2, 1, +1.0),
        "-y": (0, 2, 1, -1.0),
        "+x": (1, 2, 0, +1.0),
        "-x": (1, 2, 0, -1.0),
        "+z": (0, 1, 2, +1.0),
        "-z": (0, 1, 2, -1.0),
    }
    if normal_axis not in axis_defs:
        raise ValueError(f"Unsupported normal_axis={normal_axis!r}; expected {tuple(axis_defs)}")
    u_ax, v_ax, n_ax, n_sign = axis_defs[normal_axis]

    if surf_xyz_override is not None:
        s_ci, s_fx, s_fy, s_fz = surf_xyz_override
        pts = np.column_stack([s_fx, s_fy, s_fz]).astype(np.float64)
        s_ci = np.asarray(s_ci, dtype=np.int32)
    else:
        pts = np.column_stack([grid.bnd_fx, grid.bnd_fy, grid.bnd_fz]).astype(np.float64)
        s_ci = grid.bnd_ci

    # Keep only outer-facing side along n_ax so patch attaches cleanly to one side
    n_vals = pts[:, n_ax]
    n_mid = 0.5 * (float(n_vals.min()) + float(n_vals.max()))
    side_mask = (n_vals >= n_mid) if n_sign > 0 else (n_vals <= n_mid)
    if not np.any(side_mask):
        side_mask = np.ones(len(pts), dtype=bool)
    pts_s = pts[side_mask]
    ci_s = s_ci[side_mask]

    if center_uv_mm is None:
        u0 = float(np.median(pts_s[:, u_ax]))
        v0 = float(np.median(pts_s[:, v_ax]))
    else:
        u0, v0 = float(center_uv_mm[0]), float(center_uv_mm[1])

    u0 += float(shift_uv_mm[0])
    v0 += float(shift_uv_mm[1])
    ang = np.deg2rad(float(rot_deg))
    ca, sa = float(np.cos(ang)), float(np.sin(ang))

    # Row-major 4x4 grid centered at (0, 0)
    coords_1d = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64) * float(pitch_mm)
    target_uv: List[Tuple[float, float]] = []
    for r_idx in range(4):
        for c_idx in range(4):
            du = coords_1d[c_idx]
            dv = coords_1d[3 - r_idx]  # top row = +v, bottom row = -v
            ru = ca * du - sa * dv
            rv = sa * du + ca * dv
            target_uv.append((u0 + ru, v0 + rv))

    face_area = grid.h_m ** 2
    inv_s2 = 1.0 / (float(sigma_mm) ** 2)
    cut2 = float(cutoff_sigma) ** 2

    patches: List[Tuple[np.ndarray, np.ndarray]] = []
    tot_face_frac = np.zeros(len(ci_s), dtype=np.float64)
    n_supp: List[int] = []
    max_single_frac = 0.0
    centers_xyz: List[List[float]] = []

    for l, (tu, tv) in enumerate(target_uv):
        # First find the outermost skin point near (tu, tv) along normal_axis
        d2_uv = (pts_s[:, u_ax] - tu) ** 2 + (pts_s[:, v_ax] - tv) ** 2
        near_rad2 = max((0.75 * float(pitch_mm)) ** 2, (2.5 * float(sigma_mm)) ** 2)
        near = d2_uv <= near_rad2
        if not np.any(near):
            idx_nn = int(np.argmin(d2_uv))
        else:
            cand_idx = np.where(near)[0]
            # Pick outermost face along normal_axis among closest neighborhood
            best_n = np.argmax(n_sign * pts_s[cand_idx, n_ax])
            idx_nn = int(cand_idx[best_n])
        anchor = pts_s[idx_nn]
        d2 = np.sum((pts_s - anchor[None, :]) ** 2, axis=1) * inv_s2
        mk = d2 <= cut2
        if not np.any(mk):
            mk = np.zeros(len(pts_s), dtype=bool)
            mk[idx_nn] = True
        w = np.exp(-0.5 * d2[mk])
        w_sum = float(w.sum())
        areas = float(a_elec_m2) * (w / w_sum)
        tot_face_frac[mk] += areas / face_area
        max_single_frac = max(max_single_frac, float(areas.max() / face_area))
        patches.append((ci_s[mk].astype(np.int32), areas.astype(np.float64)))
        n_supp.append(int(mk.sum()))
        cx = float(np.sum(w * pts_s[mk, 0]) / w_sum)
        cy = float(np.sum(w * pts_s[mk, 1]) / w_sum)
        cz = float(np.sum(w * pts_s[mk, 2]) / w_sum)
        centers_xyz.append([round(cx, 2), round(cy, 2), round(cz, 2)])

    info = {
        "kernel": "planar_4x4_surface_projected_robin",
        "normal_axis": normal_axis,
        "pitch_mm": float(pitch_mm),
        "sigma_mm": float(sigma_mm),
        "shift_uv_mm": [float(shift_uv_mm[0]), float(shift_uv_mm[1])],
        "rot_deg": float(rot_deg),
        "a_elec_cm2": round(float(a_elec_m2) * 1e4, 3),
        "n_faces_min_max": [min(n_supp), max(n_supp)],
        "max_single_face_frac": round(max_single_frac, 4),
        "max_total_face_frac": round(float(tot_face_frac.max()), 4),
        "centers_xyz_mm": centers_xyz,
    }
    return patches, info


def collect_all_exposed_faces(grid: FVM3DGrid) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect all 6-direction exposed surface faces `(ci, fx, fy, fz)` for arbitrary patch sides."""
    active = grid.vol > 0
    nx, ny, nz = active.shape
    h = grid.spacing_mm
    ixs, iys, izs = np.where(active)
    b_ci, b_fx, b_fy, b_fz = [], [], [], []
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        nx_i = ixs + dx
        ny_i = iys + dy
        nz_i = izs + dz
        oob = (nx_i < 0) | (nx_i >= nx) | (ny_i < 0) | (ny_i >= ny) | (nz_i < 0) | (nz_i >= nz)
        is_air = np.zeros(len(ixs), dtype=bool)
        inb = ~oob
        is_air[inb] = ~active[nx_i[inb], ny_i[inb], nz_i[inb]]
        mk = oob | is_air
        if np.any(mk):
            kx, ky, kz = ixs[mk], iys[mk], izs[mk]
            b_ci.append(grid.idx_map[kx, ky, kz])
            b_fx.append(grid.xs[kx] + 0.5 * dx * h)
            b_fy.append(grid.ys[ky] + 0.5 * dy * h)
            b_fz.append(grid.zs[kz] + 0.5 * dz * h)
    return (
        np.concatenate(b_ci).astype(np.int32),
        np.concatenate(b_fx).astype(np.float64),
        np.concatenate(b_fy).astype(np.float64),
        np.concatenate(b_fz).astype(np.float64),
    )


def make_sphere_mask_brain(
    grid: FVM3DGrid,
    center_mm: Sequence[float],
    diameter_mm: float,
    brain_labels: Sequence[int] = (5, 6),
) -> np.ndarray:
    """Boolean mask on active voxels for a sphere restricted to `brain_labels` (default GM/WM 5,6)."""
    r_mm = 0.5 * float(diameter_mm)
    c = np.asarray(center_mm, dtype=np.float64)
    d2 = np.sum((grid.act_xyz - c[None, :]) ** 2, axis=1)
    lbl_mask = np.isin(grid.act_labels, np.asarray(brain_labels, dtype=grid.act_labels.dtype))
    return (d2 <= r_mm * r_mm) & lbl_mask


# ---------------------------------------------------------------------------
# Complex-symmetric 3D FVM-CEM matrix assembly
# ---------------------------------------------------------------------------


def check_symmetry(A: sp.csr_matrix) -> float:
    """Return normalized complex-symmetry defect `max|A - A^T| / max|A|`."""
    diff = A - A.T
    diff.eliminate_zeros()
    if diff.nnz == 0:
        return 0.0
    denom = max(float(np.max(np.abs(A.data))), 1e-30) if A.nnz else 1.0
    return float(np.max(np.abs(diff.data)) / denom)


def assemble_fvm_cem_complex(
    grid: FVM3DGrid,
    gamma_act: np.ndarray,
    elec_patches: Sequence[Tuple[np.ndarray, np.ndarray]],
    z_l: complex | Sequence[complex],
    dtype=np.complex128,
    check_sym: bool = False,
) -> sp.csr_matrix:
    """Assemble complex-symmetric `(N_act + L) x (N_act + L)` FVM-CEM matrix (`A = A^T`).

    Supports homogeneous or multi-region voxel grids and scalar or per-electrode
    contact impedance `z_l(omega)` [Ohm * m^2]. A real positive rank-1 gauge term
    `alpha * 1_U 1_U^T / L` preserves `A = A^T` while enforcing `sum(U_l) = 0`.
    """
    n_act = grid.n_act
    h_m = grid.h_m
    L = len(elec_patches)
    gam = np.asarray(gamma_act, dtype=dtype)
    if gam.shape != (n_act,):
        raise ValueError(f"Expected gamma_act shape ({n_act},), got {gam.shape}")

    if np.ndim(z_l) == 0:
        z_vec = np.full(L, z_l, dtype=dtype)
    else:
        z_vec = np.asarray(z_l, dtype=dtype)
        if z_vec.shape != (L,):
            raise ValueError(f"Expected z_l length {L}, got {z_vec.shape}")

    i0 = grid.pair_i0
    i1 = grid.pair_i1
    g0 = gam[i0]
    g1 = gam[i1]
    g_face = (2.0 * g0 * g1 / (g0 + g1)) * h_m

    diag = np.zeros(n_act, dtype=dtype)
    np.add.at(diag, i0, g_face)
    np.add.at(diag, i1, g_face)

    r_ex: List[np.ndarray] = []
    c_ex: List[np.ndarray] = []
    v_ex: List[np.ndarray] = []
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
    A.sort_indices()
    if check_sym:
        sym_err = check_symmetry(A)
        if sym_err > 1e-14:
            raise AssertionError(f"Assembled FVM-CEM matrix violated A=A^T: sym_err={sym_err:.3e}")
    return A


# ---------------------------------------------------------------------------
# Optional Numba parallel SSOR-COCG kernel + exact pure-NumPy/SciPy fallback
# ---------------------------------------------------------------------------

if HAS_NUMBA:

    @nb.njit(cache=False)
    def _ssor_split_csr_nb(indptr, indices, data, n):
        d_vals = np.zeros(n, dtype=data.dtype)
        diag_pos = np.empty(n, dtype=np.int32)
        for i in range(n):
            dp = -1
            for p in range(indptr[i], indptr[i + 1]):
                if indices[p] == i:
                    d_vals[i] = data[p]
                    dp = p
                    break
            diag_pos[i] = dp
        return d_vals, diag_pos

    @nb.njit(cache=False)
    def _csr_matvec_c_nb(indptr, indices, data, x, y):
        n = len(x)
        for i in range(n):
            s = 0.0 + 0.0j
            for p in range(indptr[i], indptr[i + 1]):
                s += data[p] * x[indices[p]]
            y[i] = s

    @nb.njit(cache=False)
    def _ssor_cocg_single_c_nb(indptr, indices, data, diag_pos, d_vals, omega, b, x, rtol, maxiter):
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

        _csr_matvec_c_nb(indptr, indices, data, x, q)
        rnorm2 = 0.0
        for i in range(n):
            ri = b[i] - q[i]
            r[i] = ri
            rnorm2 += ri.real * ri.real + ri.imag * ri.imag
        if np.sqrt(rnorm2) <= rtol * bnorm:
            return 0, np.sqrt(rnorm2) / bnorm, 0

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
            rho += r[i] * z[i]  # BILINEAR x^T y (no conjugation!)
        if abs(rho) == 0.0:
            return 0, np.sqrt(rnorm2) / bnorm, -2

        target2 = (rtol * bnorm) ** 2
        for k in range(1, maxiter + 1):
            _csr_matvec_c_nb(indptr, indices, data, p, q)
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
                _csr_matvec_c_nb(indptr, indices, data, x, q)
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

        _csr_matvec_c_nb(indptr, indices, data, x, q)
        rt2 = 0.0
        for i in range(n):
            di = b[i] - q[i]
            rt2 += di.real * di.real + di.imag * di.imag
        return maxiter, np.sqrt(rt2) / bnorm, -1

    @nb.njit(parallel=True, cache=False)
    def _ssor_cocg_batch_c_nb(indptr, indices, data, diag_pos, d_vals, omega, B, X, rtol, maxiter):
        L = B.shape[0]
        iters_arr = np.zeros(L, dtype=np.int32)
        res_arr = np.zeros(L, dtype=np.float64)
        info_arr = np.zeros(L, dtype=np.int32)
        for a in nb.prange(L):
            it, res, inf = _ssor_cocg_single_c_nb(
                indptr, indices, data, diag_pos, d_vals, omega, B[a], X[a], rtol, maxiter
            )
            iters_arr[a] = it
            res_arr[a] = res
            info_arr[a] = inf
        return iters_arr, res_arr, info_arr


def _make_scipy_ssor_precond(A: sp.csr_matrix, omega: float):
    """Exact complex-symmetric SSOR preconditioner `(D/w + L)^{-T} (D/w) (D/w + L)^{-1}`."""
    d_w = A.diagonal().astype(np.complex128) / float(omega)
    L_fac = (sp.tril(A, k=-1, format="csc") + sp.diags(d_w, format="csc")).tocsc()
    U_fac = (sp.triu(A, k=1, format="csc") + sp.diags(d_w, format="csc")).tocsc()
    solve_L = spla.factorized(L_fac)
    solve_U = spla.factorized(U_fac)

    def _apply(r: np.ndarray) -> np.ndarray:
        y = solve_L(r)
        return solve_U(d_w * y)

    return _apply


def _ssor_cocg_batch_scipy(
    A: sp.csr_matrix,
    B: np.ndarray,
    X: np.ndarray,
    omega: float,
    rtol: float,
    maxiter: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact pure-NumPy/SciPy SSOR-COCG fallback (bilinear `x^T y`, NEVER Hermitian `cg`)."""
    M_apply = _make_scipy_ssor_precond(A, omega=omega)
    n_rhs = B.shape[0]
    iters_arr = np.zeros(n_rhs, dtype=np.int32)
    res_arr = np.zeros(n_rhs, dtype=np.float64)
    info_arr = np.zeros(n_rhs, dtype=np.int32)

    for a in range(n_rhs):
        b = B[a]
        x = X[a]
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            x[:] = 0.0
            continue
        r = b - A @ x
        rnorm = float(np.linalg.norm(r))
        if rnorm <= rtol * bnorm:
            res_arr[a] = rnorm / bnorm
            continue
        z = M_apply(r)
        p = z.copy()
        rho = np.dot(r, z)  # BILINEAR x^T y (no conjugation!)
        if abs(rho) == 0.0:
            res_arr[a] = rnorm / bnorm
            info_arr[a] = -2
            continue

        target = rtol * bnorm
        converged = False
        for k in range(1, maxiter + 1):
            q = A @ p
            denom = np.dot(p, q)  # BILINEAR
            if abs(denom) < 1e-300:
                iters_arr[a] = k
                res_arr[a] = float(np.linalg.norm(r)) / bnorm
                info_arr[a] = -3
                converged = True
                break
            alpha = rho / denom
            x += alpha * p
            r -= alpha * q
            rnorm = float(np.linalg.norm(r))
            if rnorm <= target:
                r_true = b - A @ x
                rt_rel = float(np.linalg.norm(r_true)) / bnorm
                if rt_rel <= rtol * 1.05:
                    iters_arr[a] = k
                    res_arr[a] = rt_rel
                    converged = True
                    break
                r = r_true
            z = M_apply(r)
            rho_new = np.dot(r, z)
            if abs(rho) < 1e-300:
                iters_arr[a] = k
                res_arr[a] = rnorm / bnorm
                info_arr[a] = -4
                converged = True
                break
            beta = rho_new / rho
            p = z + beta * p
            rho = rho_new

        if not converged:
            iters_arr[a] = maxiter
            res_arr[a] = float(np.linalg.norm(b - A @ x)) / bnorm
            info_arr[a] = -1

    return iters_arr, res_arr, info_arr


def solve_ssor_cocg_batch(
    A: sp.csr_matrix,
    B: np.ndarray,
    x0: Optional[np.ndarray] = None,
    omega: float = DEFAULT_OMEGA,
    rtol: float = DEFAULT_RTOL,
    maxiter: int = 2500,
    batch_size: int = 8,
    use_numba: Optional[bool] = None,
) -> Tuple[np.ndarray, Dict]:
    """Solve `A X = B` for complex-symmetric `A = A^T` (`complex128`) in cache-friendly RHS batches.

    Parameters
    ----------
    A : sp.csr_matrix
        Complex-symmetric matrix `(dim, dim)`.
    B : np.ndarray
        Right-hand sides shaped `(n_rhs, dim)` or `(dim,)`.
    x0 : np.ndarray, optional
        Initial guess shaped matching `B`.
    omega : float
        SSOR relaxation factor (default `1.55`).
    rtol : float
        Target relative residual tolerance (default `1e-10`). Logs a warning if a
        solve finishes in `(1e-10, 1e-9]` (`used_fallback_tol=True`).
    batch_size : int
        RHS batch size (default `8`, yielding `2 x 8` batches for 16-electrode `G2a`
        covering both `opp_unique_d8` and `skip5_d6` in a single solve).
    use_numba : bool, optional
        Force Numba (`True`), force SciPy fallback (`False`), or auto-detect (`None`).
    """
    t0 = time.perf_counter()
    if use_numba is None:
        run_nb = HAS_NUMBA
    elif use_numba and not HAS_NUMBA:
        raise ImportError("use_numba=True requested, but numba is not installed")
    else:
        run_nb = bool(use_numba)

    A_csr = A.tocsr()
    A_csr.sort_indices()
    B_arr = np.asarray(B, dtype=np.complex128)
    single_rhs = B_arr.ndim == 1
    if single_rhs:
        B_arr = B_arr[None, :]
    n_rhs, dim = B_arr.shape
    if A_csr.shape != (dim, dim):
        raise ValueError(f"RHS shape {B_arr.shape} incompatible with A shape {A_csr.shape}")

    if x0 is None:
        X_all = np.zeros((n_rhs, dim), dtype=np.complex128)
    else:
        x0_arr = np.asarray(x0, dtype=np.complex128)
        if single_rhs and x0_arr.ndim == 1:
            x0_arr = x0_arr[None, :]
        X_all = np.ascontiguousarray(x0_arr, dtype=np.complex128).copy()

    bs = max(1, int(batch_size))
    iters_all = np.zeros(n_rhs, dtype=np.int32)
    res_all = np.zeros(n_rhs, dtype=np.float64)
    info_all = np.zeros(n_rhs, dtype=np.int32)

    if run_nb:
        indptr = A_csr.indptr.astype(np.int32, copy=False)
        indices = A_csr.indices.astype(np.int32, copy=False)
        data = A_csr.data.astype(np.complex128, copy=False)
        d_vals, diag_pos = _ssor_split_csr_nb(indptr, indices, data, dim)
        for s in range(0, n_rhs, bs):
            e = min(s + bs, n_rhs)
            B_blk = np.ascontiguousarray(B_arr[s:e], dtype=np.complex128)
            X_blk = np.ascontiguousarray(X_all[s:e], dtype=np.complex128)
            its, rs, inf = _ssor_cocg_batch_c_nb(
                indptr, indices, data, diag_pos, d_vals, float(omega), B_blk, X_blk, float(rtol), int(maxiter)
            )
            X_all[s:e] = X_blk
            iters_all[s:e] = its
            res_all[s:e] = rs
            info_all[s:e] = inf
        backend = "numba"
    else:
        for s in range(0, n_rhs, bs):
            e = min(s + bs, n_rhs)
            B_blk = np.ascontiguousarray(B_arr[s:e], dtype=np.complex128)
            X_blk = np.ascontiguousarray(X_all[s:e], dtype=np.complex128)
            its, rs, inf = _ssor_cocg_batch_scipy(
                A_csr, B_blk, X_blk, float(omega), float(rtol), int(maxiter)
            )
            X_all[s:e] = X_blk
            iters_all[s:e] = its
            res_all[s:e] = rs
            info_all[s:e] = inf
        backend = "scipy_fallback"

    if np.any(info_all != 0):
        raise RuntimeError(
            f"ssor_cocg ({backend}) failed: info={info_all.tolist()}, "
            f"iters={iters_all.tolist()}, res={res_all.tolist()}"
        )

    max_res = float(res_all.max())
    used_fallback = False
    if max_res > rtol * 1.05:
        if max_res <= FALLBACK_RTOL:
            used_fallback = True
            logger.warning(
                "ssor_cocg (%s) hit fallback tolerance: max_rel_res=%.3e (target rtol=%.3e)",
                backend,
                max_res,
                rtol,
            )
        else:
            raise AssertionError(
                f"ssor_cocg ({backend}) relative residual {max_res:.3e} exceeded {FALLBACK_RTOL:.3e}"
            )

    stats = {
        "method": f"ssor_cocg_{backend}_b{bs}(w={float(omega):.2f})",
        "backend": backend,
        "solve_time_s": round(time.perf_counter() - t0, 4),
        "tot_iters": int(iters_all.sum()),
        "max_iters": int(iters_all.max()),
        "max_rel_res": max_res,
        "used_fallback_tol": used_fallback,
    }
    return (X_all[0] if single_rhs else X_all), stats


def solve_all_electrodes_fvm3d(
    A: sp.csr_matrix,
    n_act: int,
    L: int = 16,
    omega: float = DEFAULT_OMEGA,
    x0_mat: Optional[np.ndarray] = None,
    rtol: float = DEFAULT_RTOL,
    maxiter: int = 2500,
    batch_size: int = 8,
    use_numba: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Solve all `L` zero-sum electrode basis vectors `I_l = delta_{la} - 1/L` in batched RHS.

    With `L=16` and `batch_size=8` (`2 x 8` batches), the returned `(U_mat, X_sol)` supports
    both `opp_unique_d8` and `skip5_d6` on `G2a` from a single FVM-CEM solve.
    """
    dim = int(n_act) + int(L)
    B = np.zeros((L, dim), dtype=np.complex128)
    for a in range(L):
        B[a, n_act:dim] = -1.0 / L
        B[a, n_act + a] += 1.0

    x0_b = None if x0_mat is None else np.ascontiguousarray(x0_mat.T, dtype=np.complex128)
    X_rows, stats = solve_ssor_cocg_batch(
        A,
        B,
        x0=x0_b,
        omega=omega,
        rtol=rtol,
        maxiter=maxiter,
        batch_size=batch_size,
        use_numba=use_numba,
    )
    X_sol = np.ascontiguousarray(X_rows.T)
    U_mat = X_sol[n_act:dim, :].copy()
    max_gauge = float(np.max(np.abs(U_mat.sum(axis=0))))
    recip_err = float(np.max(np.abs(U_mat - U_mat.T)) / max(float(np.max(np.abs(U_mat))), 1e-30))
    res_all = A @ X_sol - B.T
    max_cons = float(np.max(np.abs(res_all[n_act:dim, :].sum(axis=0))))
    stats.update(
        {
            "recip_err": recip_err,
            "gauge_err": max_gauge,
            "conservation_err": max_cons,
        }
    )
    return U_mat, X_sol, stats


# ---------------------------------------------------------------------------
# Adjoint electrode Jacobians & Geselowitz / Maxwell-Wagner Born operators
# ---------------------------------------------------------------------------


def build_adjoint_jacobians_all(
    grid: FVM3DGrid,
    gam: np.ndarray,
    X_sol: np.ndarray,
    th_rad: Sequence[float],
    zs_mm: Sequence[float],
    z_l: complex | Sequence[complex],
    a_elec_m2: float,
    sigma_t: float = 5.0,
    sigma_z: float = 5.0,
    h_th: float = 1e-4,
    h_z: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(J_th, J_ax, J_zl)` each `(L, L, L)` `complex128` via `A = A^T` adjoint.

    - `J_th[l] = dU / d(theta_l [rad])`          (2nd-order central FD on smooth patch weights)
    - `J_ax[l] = dU / d(z_axial_l [mm])`         (2nd-order central FD on smooth patch weights)
    - `J_zl[l] = dU / d(z_contact_l [Ohm*m^2])`  (exact analytic: `dge/dz_l = -ge^2 / areas`)
    """
    L = len(th_rad)
    n_act = grid.n_act
    h_m = grid.h_m
    gam_arr = np.asarray(gam, dtype=np.complex128)
    z_vec = (
        np.full(L, z_l, dtype=np.complex128)
        if np.ndim(z_l) == 0
        else np.asarray(z_l, dtype=np.complex128)
    )

    J_th = np.zeros((L, L, L), dtype=np.complex128)
    J_ax = np.zeros((L, L, L), dtype=np.complex128)
    J_zl = np.zeros((L, L, L), dtype=np.complex128)
    nom_patches, _ = build_smooth_electrodes(grid, th_rad, zs_mm, sigma_t, sigma_z, a_elec_m2)

    def _elec_dge_pos(l_idx: int, eps_t: float = 0.0, eps_z: float = 0.0):
        th_val = float(th_rad[l_idx])
        z_val = float(zs_mm[l_idx])
        p_plus, _ = build_smooth_electrodes(
            grid, [th_val + eps_t], [z_val + eps_z], sigma_t, sigma_z, a_elec_m2
        )
        p_minus, _ = build_smooth_electrodes(
            grid, [th_val - eps_t], [z_val - eps_z], sigma_t, sigma_z, a_elec_m2
        )
        cp, ap = p_plus[0]
        cm, am = p_minus[0]
        all_c = np.unique(np.concatenate([cp, cm]))
        pos = {int(c): k for k, c in enumerate(all_c)}
        da = np.zeros(len(all_c), dtype=np.float64)
        for c, a in zip(cp, ap):
            da[pos[int(c)]] += a
        for c, a in zip(cm, am):
            da[pos[int(c)]] -= a
        denom = 2.0 * (eps_t if eps_t > 0.0 else eps_z)
        dge = (da / denom) / (z_vec[l_idx] + 0.5 * h_m / gam_arr[all_c])
        return all_c, dge

    for l in range(L):
        u_idx = n_act + l
        cs, dge = _elec_dge_pos(l, eps_t=h_th, eps_z=0.0)
        diff = X_sol[cs, :] - X_sol[u_idx : u_idx + 1, :]
        J_th[l] = -(diff.T * dge[None, :]) @ diff

        cs, dge = _elec_dge_pos(l, eps_t=0.0, eps_z=h_z)
        diff = X_sol[cs, :] - X_sol[u_idx : u_idx + 1, :]
        J_ax[l] = -(diff.T * dge[None, :]) @ diff

        c_nom, a_nom = nom_patches[l]
        ge_nom = a_nom / (z_vec[l] + 0.5 * h_m / gam_arr[c_nom])
        neg_dge_dz = (ge_nom * ge_nom) / a_nom
        diff_n = X_sol[c_nom, :] - X_sol[u_idx : u_idx + 1, :]
        J_zl[l] = (diff_n.T * neg_dge_dz[None, :]) @ diff_n

    return J_th, J_ax, J_zl


def protocol_pair_indices(proto_tuple: Sequence) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten `src.protocols` tuple into `(ea, eb, ma, mb)` arrays matching `extract_all_protocols`."""
    ea_l, eb_l, ma_l, mb_l = [], [], [], []
    for p in proto_tuple:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        m3 = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_m = m3.shape[1]
        for k in range(n_exc):
            ea_l.append(np.full(n_m, ex[k, 0], dtype=np.int32))
            eb_l.append(np.full(n_m, ex[k, 1], dtype=np.int32))
            ma_l.append(m3[k, :, 0].astype(np.int32))
            mb_l.append(m3[k, :, 1].astype(np.int32))
    return (
        np.concatenate(ea_l),
        np.concatenate(eb_l),
        np.concatenate(ma_l),
        np.concatenate(mb_l),
    )


class BrainAdjointModel:
    """Discrete Geselowitz adjoint sensitivity operator on 3D harmonic-mean FVM.

    Provides:
      - `predict_lin_adjoint`: standard first-order `S_lin @ d_gamma`
      - `predict_mw_born`: dipole-matched Maxwell-Wagner corrected Born:
            dg_mw = 3 * gam_bg * (gam_inc - gam_bg) / (gam_inc + 2 * gam_bg)
        Validated on 3D head `3888381` (`stage3c_loc_stress`): `cos = +0.990..+0.998`,
        `rel = 0.115..0.187` vs `S_lin` `0.385..1.821` on 30 mm center lesions.
      - `predict_face_born`: exact harmonic face-conductance change on unperturbed `X_sol`.

    Caveat: pathology brackets evaluated with this operator should retain their
    provenance tags (`APPROX_DIGITIZED`, `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`,
    `PARAMETRIC_MIXING_BRACKET`, `NEEDS_MANUAL_CITATION_CHECK`).
    """

    def __init__(
        self,
        grid: FVM3DGrid,
        gam1: np.ndarray,
        gam2: np.ndarray,
        X1: np.ndarray,
        X2: np.ndarray,
        protos: Dict[str, Tuple],
        prot_names: Sequence[str],
        roi_labels: Sequence[int] = (5, 6),
    ):
        self.grid = grid
        self.h_m = grid.h_m
        self.brain_mask = np.isin(grid.act_labels, np.asarray(roi_labels, dtype=grid.act_labels.dtype))
        self.brain_act_idx = np.where(self.brain_mask)[0].astype(np.int32)
        self.n_brain = int(self.brain_act_idx.size)
        self.brain_xyz = grid.act_xyz[self.brain_act_idx].astype(np.float64)
        self.brain_labels = grid.act_labels[self.brain_act_idx].copy()
        self.act_to_brain = np.full(grid.n_act, -1, dtype=np.int32)
        self.act_to_brain[self.brain_act_idx] = np.arange(self.n_brain, dtype=np.int32)

        self.gam1 = np.asarray(gam1, dtype=np.complex128)
        self.gam2 = np.asarray(gam2, dtype=np.complex128)
        self.gam1_brain = self.gam1[self.brain_act_idx]
        self.gam2_brain = self.gam2[self.brain_act_idx]

        i0 = grid.pair_i0
        i1 = grid.pair_i1
        f_keep = self.brain_mask[i0] | self.brain_mask[i1]
        self.f_i0 = i0[f_keep].astype(np.int32)
        self.f_i1 = i1[f_keep].astype(np.int32)
        self.f_b0 = self.act_to_brain[self.f_i0]
        self.f_b1 = self.act_to_brain[self.f_i1]
        self.n_faces = int(self.f_i0.size)

        self.g1_0 = self.gam1[self.f_i0]
        self.g1_1 = self.gam1[self.f_i1]
        self.g2_0 = self.gam2[self.f_i0]
        self.g2_1 = self.gam2[self.f_i1]
        self.gf1_nom = (2.0 * self.g1_0 * self.g1_1 / (self.g1_0 + self.g1_1)) * self.h_m
        self.gf2_nom = (2.0 * self.g2_0 * self.g2_1 / (self.g2_0 + self.g2_1)) * self.h_m
        self.dg1_d0 = 2.0 * self.h_m * (self.g1_1 ** 2) / ((self.g1_0 + self.g1_1) ** 2)
        self.dg1_d1 = 2.0 * self.h_m * (self.g1_0 ** 2) / ((self.g1_0 + self.g1_1) ** 2)
        self.dg2_d0 = 2.0 * self.h_m * (self.g2_1 ** 2) / ((self.g2_0 + self.g2_1) ** 2)
        self.dg2_d1 = 2.0 * self.h_m * (self.g2_0 ** 2) / ((self.g2_0 + self.g2_1) ** 2)

        self.dx1 = (X1[self.f_i0, :] - X1[self.f_i1, :]).astype(np.complex128)
        self.dx2 = (X2[self.f_i0, :] - X2[self.f_i1, :]).astype(np.complex128)

        self.prot_pairs = {p: protocol_pair_indices(protos[p]) for p in prot_names}
        self.prot_names = tuple(prot_names)

        m0 = self.f_b0 >= 0
        m1 = self.f_b1 >= 0
        b0_v = self.f_b0[m0]
        b1_v = self.f_b1[m1]
        f0_v = np.where(m0)[0]
        f1_v = np.where(m1)[0]
        self._B1 = sp.csr_matrix(
            (np.concatenate([self.dg1_d0[m0], self.dg1_d1[m1]]), (np.concatenate([b0_v, b1_v]), np.concatenate([f0_v, f1_v]))),
            shape=(self.n_brain, self.n_faces),
        )
        self._B2 = sp.csr_matrix(
            (np.concatenate([self.dg2_d0[m0], self.dg2_d1[m1]]), (np.concatenate([b0_v, b1_v]), np.concatenate([f0_v, f1_v]))),
            shape=(self.n_brain, self.n_faces),
        )

        self.S1_lin: Dict[str, np.ndarray] = {}
        self.S2_lin: Dict[str, np.ndarray] = {}
        chk = 32
        for p in self.prot_names:
            ea, eb, ma, mb = self.prot_pairs[p]
            M = len(ea)
            S1 = np.zeros((M, self.n_brain), dtype=np.complex128)
            S2 = np.zeros((M, self.n_brain), dtype=np.complex128)
            for s0 in range(0, M, chk):
                s1 = min(s0 + chk, M)
                d_ex1 = self.dx1[:, ea[s0:s1]] - self.dx1[:, eb[s0:s1]]
                d_me1 = self.dx1[:, ma[s0:s1]] - self.dx1[:, mb[s0:s1]]
                S1[s0:s1, :] = (self._B1 @ (-(d_ex1 * d_me1))).T

                d_ex2 = self.dx2[:, ea[s0:s1]] - self.dx2[:, eb[s0:s1]]
                d_me2 = self.dx2[:, ma[s0:s1]] - self.dx2[:, mb[s0:s1]]
                S2[s0:s1, :] = (self._B2 @ (-(d_ex2 * d_me2))).T
            self.S1_lin[p] = S1
            self.S2_lin[p] = S2

        f_idx_all = np.concatenate([f0_v, f1_v])
        b_idx_all = np.concatenate([b0_v, b1_v])
        self._vox_to_face = sp.csr_matrix(
            (np.ones(len(f_idx_all), dtype=np.int8), (b_idx_all, f_idx_all)),
            shape=(self.n_brain, self.n_faces),
        )

    def sphere_brain_indices(
        self,
        center_xyz: Sequence[float],
        diam_mm: float,
    ) -> np.ndarray:
        """Return ROI voxel indices inside the sphere `(center_xyz, diam_mm)`."""
        c = np.asarray(center_xyz, dtype=np.float64)
        r = 0.5 * float(diam_mm)
        d2 = np.sum((self.brain_xyz - c[None, :]) ** 2, axis=1)
        return np.where(d2 <= r * r)[0].astype(np.int32)

    def predict_lin_adjoint(
        self,
        b_idx: np.ndarray,
        g1_inc: complex,
        g2_inc: complex,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """First-order linearized Geselowitz adjoint prediction `S_lin @ (g_inc - g_bg)`."""
        idx = np.asarray(b_idx, dtype=np.int32)
        dg1 = complex(g1_inc) - self.gam1_brain[idx]
        dg2 = complex(g2_inc) - self.gam2_brain[idx]
        dv1 = {p: self.S1_lin[p][:, idx] @ dg1 for p in self.prot_names}
        dv2 = {p: self.S2_lin[p][:, idx] @ dg2 for p in self.prot_names}
        return dv1, dv2

    def predict_mw_born(
        self,
        b_idx: np.ndarray,
        g1_inc: complex,
        g2_inc: complex,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Dipole-matched Maxwell-Wagner corrected Born prediction for spherical inclusions.

        Uses effective contrast `dg_mw = 3 * g_bg * (g_inc - g_bg) / (g_inc + 2 * g_bg)`
        matching the verified `stage3c_loc_stress` sign and formula.
        """
        idx = np.asarray(b_idx, dtype=np.int32)
        gb1 = self.gam1_brain[idx]
        gb2 = self.gam2_brain[idx]
        g1 = complex(g1_inc)
        g2 = complex(g2_inc)
        dg1_mw = 3.0 * gb1 * (g1 - gb1) / (g1 + 2.0 * gb1)
        dg2_mw = 3.0 * gb2 * (g2 - gb2) / (g2 + 2.0 * gb2)
        dv1 = {p: self.S1_lin[p][:, idx] @ dg1_mw for p in self.prot_names}
        dv2 = {p: self.S2_lin[p][:, idx] @ dg2_mw for p in self.prot_names}
        return dv1, dv2

    def predict_face_born(
        self,
        b_idx: np.ndarray,
        g1_inc: complex,
        g2_inc: complex,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """First-order Born with exact harmonic face-conductance change (zero extra solves)."""
        idx = np.asarray(b_idx, dtype=np.int32)
        in_inc = np.zeros(self.n_brain, dtype=bool)
        in_inc[idx] = True
        f_idx = np.unique(self._vox_to_face[idx].indices)
        b0 = self.f_b0[f_idx]
        b1 = self.f_b1[f_idx]
        m0 = (b0 >= 0) & in_inc[np.maximum(b0, 0)]
        m1 = (b1 >= 0) & in_inc[np.maximum(b1, 0)]

        ng1_0 = np.where(m0, complex(g1_inc), self.g1_0[f_idx])
        ng1_1 = np.where(m1, complex(g1_inc), self.g1_1[f_idx])
        ng2_0 = np.where(m0, complex(g2_inc), self.g2_0[f_idx])
        ng2_1 = np.where(m1, complex(g2_inc), self.g2_1[f_idx])
        dgf1 = (2.0 * ng1_0 * ng1_1 / (ng1_0 + ng1_1)) * self.h_m - self.gf1_nom[f_idx]
        dgf2 = (2.0 * ng2_0 * ng2_1 / (ng2_0 + ng2_1)) * self.h_m - self.gf2_nom[f_idx]

        dx1_f = self.dx1[f_idx, :]
        dx2_f = self.dx2[f_idx, :]
        dU1 = -(dx1_f.T * dgf1[None, :]) @ dx1_f
        dU2 = -(dx2_f.T * dgf2[None, :]) @ dx2_f
        dv1, dv2 = {}, {}
        for p in self.prot_names:
            ea, eb, ma, mb = self.prot_pairs[p]
            dv1[p] = (dU1[ma, ea] - dU1[mb, ea]) - (dU1[ma, eb] - dU1[mb, eb])
            dv2[p] = (dU2[ma, ea] - dU2[mb, ea]) - (dU2[ma, eb] - dU2[mb, eb])
        return dv1, dv2
