#!/usr/bin/env python3
"""Generate Gate 0 multi-area 3D complex fdEIT datasets from real anatomical geometries.

Uses the verified complex-symmetric 3D FVM-CEM solver (`src/fvm3d_cem.py`) directly on:
  1. `cranial`   — Real UCLH `SAH262.mat` 3D human head mesh (48,394 vtx, 262,368 tets;
                   4 compartments: skull, brain, scalp, CSF) + multi-subject variants.
  2. `thorax`    — Real EIDORS `adult_male.mat` human thorax + left/right lung contours
                   and 512x512 CT background image + multi-subject variants.
  3. `extremity` — 3D anatomical limb (arm/thigh/calf: skin/fat, muscle, eccentric bone)
                   + multi-subject variants.

Exports standardized Gate 0 `.npz` archives validated by `src.dataset_schema`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from matplotlib.path import Path as MplPath
import scipy.io as sio
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_schema import Gate0Dataset, save_gate0_npz
from src.fvm3d_cem import (
    BrainAdjointModel,
    admittivity,
    assemble_fvm_cem_complex,
    build_adjoint_jacobians_all,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    extract_all_protocols,
    make_ring_coords,
    solve_all_electrodes_fvm3d,
)

DEFAULT_SAH262 = Path(
    "/run/media/chise/Windows-SSD/Users/LENOVO/Documents/MATLAB/SAH262.mat"
)
DEFAULT_EIDORS_THORAX = Path(
    "/run/media/chise/Windows-SSD/Users/LENOVO/Documents/MATLAB/eidors-v3.12-ng/"
    "eidors/models/shape_library/adult_male.mat"
)

# Gabriel (1996c) / schema 1.1 complex admittivities at 10 kHz & 100 kHz
F1_HZ = 10_000.0
F2_HZ = 100_000.0
Z1_NOM = 0.005 * (1.0 - 0.35j)  # Ohm*m^2 contact impedance at 10 kHz
Z2_NOM = 0.003 * (1.0 - 0.15j)  # Ohm*m^2 contact impedance at 100 kHz


def _voxelize_sah262(
    sah262_path: Path,
    spacing_mm: float = 8.0,
    scale_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Voxelize real UCLH SAH262.mat 3D tetrahedral human head mesh."""
    m = sio.loadmat(sah262_path, squeeze_me=True)
    vtx = np.asarray(m["vtx"], dtype=np.float64) * np.asarray(scale_xyz, dtype=np.float64)[None, :]
    tri = np.asarray(m["tri"], dtype=np.int64) - 1  # MATLAB 1-based -> 0-based
    ref = np.asarray(m["materials"]["ref"].item(), dtype=np.uint8).reshape(-1)
    # SAH262 ref: 1=skull, 2=brain, 3=scalp, 4=CSF

    # Focus on cranial volume around belt (z in [-55, +75] mm) for fast, crisp FVM
    cent = vtx[tri].mean(axis=1)
    keep = (cent[:, 2] >= -55.0) & (cent[:, 2] <= 75.0)
    cent = cent[keep]
    ref = ref[keep]

    pad = spacing_mm * 1.5
    xs = np.arange(cent[:, 0].min() - pad, cent[:, 0].max() + pad + 1e-6, spacing_mm)
    ys = np.arange(cent[:, 1].min() - pad, cent[:, 1].max() + pad + 1e-6, spacing_mm)
    zs = np.arange(-48.0, 72.0 + 1e-6, spacing_mm)

    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])

    tree = cKDTree(cent)
    dists, idxs = tree.query(pts, k=1)
    labels = np.where(dists <= spacing_mm * 0.95, ref[idxs], 0).astype(np.uint8)
    vol = labels.reshape(len(xs), len(ys), len(zs))

    iz_belt = int(np.argmin(np.abs(zs - 18.0)))
    center_xy = np.array([float(cent[:, 0].mean()), float(cent[:, 1].mean())], dtype=np.float64)
    return vol, xs, ys, zs, iz_belt, center_xy


def _voxelize_eidors_thorax(
    thorax_mat_path: Path,
    spacing_mm: float = 12.0,
    scale_xy: Tuple[float, float] = (1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, np.ndarray]:
    """Extrude real EIDORS adult_male.mat thorax & lung contours to 3D FVM volume."""
    m = sio.loadmat(thorax_mat_path, squeeze_me=True)
    # Contours are normalized roughly in [-1, 1]; scale to physiological adult thorax (~320 mm wide)
    s_mm = 160.0
    bnd = np.asarray(m["boundary"], dtype=np.float64) * s_mm
    llung = np.asarray(m["left_lung"], dtype=np.float64) * s_mm
    rlung = np.asarray(m["right_lung"], dtype=np.float64) * s_mm
    bnd[:, 0] *= scale_xy[0]
    bnd[:, 1] *= scale_xy[1]
    llung[:, 0] *= scale_xy[0]
    llung[:, 1] *= scale_xy[1]
    rlung[:, 0] *= scale_xy[0]
    rlung[:, 1] *= scale_xy[1]

    pic_img = np.asarray(m["pic"]["img"].item(), dtype=np.float32)
    pic_x = np.asarray(m["pic"]["X"].item(), dtype=np.float64) * s_mm * scale_xy[0]
    pic_y = np.asarray(m["pic"]["Y"].item(), dtype=np.float64) * s_mm * scale_xy[1]
    extent_mm = np.array([pic_x[0], pic_x[1], pic_y[0], pic_y[1]], dtype=np.float64)

    pad = spacing_mm * 1.5
    xs = np.arange(bnd[:, 0].min() - pad, bnd[:, 0].max() + pad + 1e-6, spacing_mm)
    ys = np.arange(bnd[:, 1].min() - pad, bnd[:, 1].max() + pad + 1e-6, spacing_mm)
    zs = np.arange(-72.0, 72.0 + 1e-6, spacing_mm)

    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    pts2d = np.column_stack([XX.ravel(), YY.ravel()])

    in_body = MplPath(bnd).contains_points(pts2d).reshape(len(xs), len(ys))
    in_ll = MplPath(llung).contains_points(pts2d).reshape(len(xs), len(ys))
    in_rl = MplPath(rlung).contains_points(pts2d).reshape(len(xs), len(ys))

    # Labels: 1=thorax soft tissue, 2=left lung, 3=right lung
    slice2d = np.zeros((len(xs), len(ys)), dtype=np.uint8)
    slice2d[in_body] = 1
    slice2d[in_body & in_ll] = 2
    slice2d[in_body & in_rl] = 3

    vol = np.repeat(slice2d[:, :, None], len(zs), axis=2)
    iz_belt = len(zs) // 2
    center_xy = np.array([float(bnd[:, 0].mean()), float(bnd[:, 1].mean())], dtype=np.float64)
    return vol, xs, ys, zs, iz_belt, center_xy, pic_img, extent_mm


def _voxelize_extremity(
    spacing_mm: float = 6.0,
    scale_xy: Tuple[float, float] = (1.0, 1.0),
    fat_thick_mm: float = 9.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Build realistic 3D anatomical limb (arm/thigh/calf: skin/fat, muscle, tibia/fibula)."""
    rx = 64.0 * scale_xy[0]
    ry = 58.0 * scale_xy[1]
    pad = spacing_mm * 1.5
    xs = np.arange(-rx - pad, rx + pad + 1e-6, spacing_mm)
    ys = np.arange(-ry - pad, ry + pad + 1e-6, spacing_mm)
    zs = np.arange(-60.0, 60.0 + 1e-6, spacing_mm)

    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    # Mild anatomical flattening (anterior-posterior calf/arm profile)
    r_norm = np.sqrt((XX / rx) ** 2 + (YY / ry) ** 2)
    in_limb = r_norm <= 1.0
    in_muscle = np.sqrt((XX / max(rx - fat_thick_mm, 15.0)) ** 2 + (YY / max(ry - fat_thick_mm, 15.0)) ** 2) <= 1.0
    # Eccentric primary bone (tibia/femur) + smaller fibula
    in_bone1 = ((XX - 11.0 * scale_xy[0]) ** 2 + (YY + 10.0 * scale_xy[1]) ** 2) <= (14.5 ** 2)
    in_bone2 = ((XX + 18.0 * scale_xy[0]) ** 2 + (YY + 14.0 * scale_xy[1]) ** 2) <= (7.5 ** 2)

    # Labels: 1=skin/fat, 2=muscle, 3=cortical bone
    slice2d = np.zeros((len(xs), len(ys)), dtype=np.uint8)
    slice2d[in_limb] = 1
    slice2d[in_muscle] = 2
    slice2d[in_limb & (in_bone1 | in_bone2)] = 3

    vol = np.repeat(slice2d[:, :, None], len(zs), axis=2)
    iz_belt = len(zs) // 2
    center_xy = np.array([0.0, 0.0], dtype=np.float64)
    return vol, xs, ys, zs, iz_belt, center_xy


def _mode_dielectrics(mode: str) -> Tuple[Dict[int, Tuple[complex, complex]], Tuple[int, ...], complex, complex, float]:
    """Return `(tissue_gammas, roi_labels, gam1_lesion, gam2_lesion, snr_db_default)`."""
    if mode == "cranial":
        # SAH262 ref: 1=skull, 2=brain, 3=scalp, 4=CSF
        tmap = {
            1: (admittivity(0.0204, 522.0, F1_HZ), admittivity(0.0208, 228.0, F2_HZ)),
            2: (admittivity(0.0695, 12466.0, F1_HZ), admittivity(0.0818, 2108.0, F2_HZ)),
            3: (admittivity(0.3408, 25909.0, F1_HZ), admittivity(0.3619, 8089.0, F2_HZ)),
            4: (admittivity(2.0000, 109.0, F1_HZ), admittivity(2.0000, 109.0, F2_HZ)),
        }
        # Glioblastoma / conductive mass bracket (Rasool 2023 / schema 1.1)
        g1_l = admittivity(0.300, 18000.0, F1_HZ)
        g2_l = admittivity(0.353, 3897.0, F2_HZ)
        return tmap, (2,), g1_l, g2_l, 70.0
    if mode == "thorax":
        # 1=thorax soft tissue, 2=left lung, 3=right lung
        tmap = {
            1: (admittivity(0.3408, 25909.0, F1_HZ), admittivity(0.3619, 8089.0, F2_HZ)),
            2: (admittivity(0.0932, 17170.0, F1_HZ), admittivity(0.1074, 2581.0, F2_HZ)),
            3: (admittivity(0.0932, 17170.0, F1_HZ), admittivity(0.1074, 2581.0, F2_HZ)),
        }
        # Pleural effusion / pulmonary edema fluid
        g1_l = admittivity(0.700, 5248.0, F1_HZ)
        g2_l = admittivity(0.703, 5120.0, F2_HZ)
        return tmap, (2, 3), g1_l, g2_l, 65.0
    if mode == "extremity":
        # 1=skin/fat, 2=muscle, 3=bone
        tmap = {
            1: (admittivity(0.0238, 1085.0, F1_HZ), admittivity(0.0244, 101.0, F2_HZ)),
            2: (admittivity(0.3408, 25909.0, F1_HZ), admittivity(0.3619, 8089.0, F2_HZ)),
            3: (admittivity(0.0204, 522.0, F1_HZ), admittivity(0.0208, 228.0, F2_HZ)),
        }
        # Deep hematoma / compartment edema
        g1_l = admittivity(0.700, 5248.0, F1_HZ)
        g2_l = admittivity(0.703, 5120.0, F2_HZ)
        return tmap, (2,), g1_l, g2_l, 65.0
    raise ValueError(f"Unsupported mode: {mode}")


def _rasterize_mask_slice(
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    r_mm: float,
    out_hw: Tuple[int, int] = (48, 48),
) -> np.ndarray:
    gx = np.linspace(xs[0], xs[-1], out_hw[1])
    gy = np.linspace(ys[0], ys[-1], out_hw[0])
    GX, GY = np.meshgrid(gx, gy)  # (H, W)
    return (((GX - cx) ** 2 + (GY - cy) ** 2) <= (r_mm ** 2)).astype(np.uint8)


def _resample_anatomy_slice(vol_slice_xy: np.ndarray, out_hw: Tuple[int, int] = (48, 48)) -> np.ndarray:
    """Nearest-neighbor resample `(Nx, Ny)` axial slice to `(H, W)` oriented `(y, x)`."""
    arr_yx = vol_slice_xy.T  # (Ny, Nx)
    iy = np.round(np.linspace(0, arr_yx.shape[0] - 1, out_hw[0])).astype(int)
    ix = np.round(np.linspace(0, arr_yx.shape[1] - 1, out_hw[1])).astype(int)
    return arr_yx[np.ix_(iy, ix)].astype(np.uint8)


def generate_mode_dataset(
    mode: str,
    *,
    n_subjects: int = 5,
    n_per_subject: int = 80,
    protocol: str = "opp_unique_d8",
    seed: int = 42,
    sah262_path: Path = DEFAULT_SAH262,
    thorax_mat_path: Path = DEFAULT_EIDORS_THORAX,
) -> Gate0Dataset:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + {"cranial": 0, "extremity": 100, "thorax": 200}[mode])
    tmap, roi_labels, g1_l, g2_l, snr_db = _mode_dielectrics(mode)
    protos = build_protocols((protocol,), n_el=16)

    # Multi-subject anatomical scaling (subjects 0,1,2=train, 3=val, 4=unseen OOD test)
    subj_scales = [
        (1.00, 1.00, 1.00),
        (0.95, 1.04, 0.98),
        (1.05, 0.96, 1.02),
        (0.97, 0.97, 1.00),
        (1.06, 1.03, 0.97),
    ][:n_subjects]

    V10_list, V100_list = [], []
    Vref10_list, Vref100_list = [], []
    ybin_list, sec8_list, xyzr_list, mask_list, shift_list, sid_list = [], [], [], [], [], []

    anatomy_slice_ref: Optional[np.ndarray] = None
    anatomy_image_ref: Optional[np.ndarray] = None
    extent_mm_ref: Optional[np.ndarray] = None

    for sid, (sx, sy, sz) in enumerate(subj_scales):
        if mode == "cranial":
            vol, xs, ys, zs, iz_belt, center_xy = _voxelize_sah262(
                sah262_path, spacing_mm=8.0, scale_xyz=(sx, sy, sz)
            )
            ring_name = "G2a"
            z_belt_mm = float(zs[iz_belt])
            diam_range = (20.0, 32.0)
            provenance = "SAH262_REAL_3D_HEAD_FVM_CEM_8MM"
        elif mode == "thorax":
            vol, xs, ys, zs, iz_belt, center_xy, pic_img, ext_mm = _voxelize_eidors_thorax(
                thorax_mat_path, spacing_mm=12.0, scale_xy=(sx, sy)
            )
            ring_name = "G1"
            z_belt_mm = float(zs[iz_belt])
            diam_range = (28.0, 48.0)
            provenance = "EIDORS_ADULT_MALE_CT_THORAX_FVM_CEM_12MM"
            if sid == 0:
                anatomy_image_ref = pic_img
                extent_mm_ref = ext_mm
        else:
            vol, xs, ys, zs, iz_belt, center_xy = _voxelize_extremity(
                spacing_mm=6.0, scale_xy=(sx, sy), fat_thick_mm=8.0 + 1.5 * (sid % 3)
            )
            ring_name = "G1"
            z_belt_mm = float(zs[iz_belt])
            diam_range = (16.0, 28.0)
            provenance = "ANATOMICAL_3D_LIMB_FVM_CEM_6MM"

        if sid == 0:
            anatomy_slice_ref = _resample_anatomy_slice(vol[:, :, iz_belt], (48, 48))
            if extent_mm_ref is None:
                extent_mm_ref = np.array([xs[0], xs[-1], ys[0], ys[-1]], dtype=np.float64)

        grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy)
        th_el, z_el, _ = make_ring_coords(ring_name, n_el=16, z_belt_mm=z_belt_mm)
        sig_el = max(5.0, float(grid.spacing_mm) * 0.9)
        a_elec = 1.0e-4
        el_patches, _ = build_smooth_electrodes(
            grid, th_el, z_el, sigma_t_mm=sig_el, sigma_z_mm=sig_el, a_elec_m2=a_elec
        )

        gam1 = np.zeros(grid.n_act, dtype=np.complex128)
        gam2 = np.zeros(grid.n_act, dtype=np.complex128)
        for lbl, (c1, c2) in tmap.items():
            mk = grid.act_labels == lbl
            gam1[mk] = c1
            gam2[mk] = c2

        A1 = assemble_fvm_cem_complex(grid, gam1, el_patches, Z1_NOM)
        A2 = assemble_fvm_cem_complex(grid, gam2, el_patches, Z2_NOM)
        U1, X1, _ = solve_all_electrodes_fvm3d(A1, grid.n_act, L=16, rtol=1e-9)
        U2, X2, _ = solve_all_electrodes_fvm3d(A2, grid.n_act, L=16, rtol=1e-9)
        v1_ref = extract_all_protocols(U1, protos)[protocol]
        v2_ref = extract_all_protocols(U2, protos)[protocol]
        Vref10_list.append(v1_ref)
        Vref100_list.append(v2_ref)

        adj = BrainAdjointModel(
            grid, gam1, gam2, X1, X2, protos, (protocol,), roi_labels=roi_labels
        )
        # Belt-shift & contact-impedance nuisance Jacobians for realistic perturbations
        J1_th_u, J1_ax_u, J1_zl_u = build_adjoint_jacobians_all(
            grid, gam1, X1, th_el, z_el, Z1_NOM, a_elec, sigma_t=sig_el, sigma_z=sig_el
        )
        J2_th_u, J2_ax_u, J2_zl_u = build_adjoint_jacobians_all(
            grid, gam2, X2, th_el, z_el, Z2_NOM, a_elec, sigma_t=sig_el, sigma_z=sig_el
        )
        J1_th = np.column_stack([extract_all_protocols(J1_th_u[l], protos)[protocol] for l in range(16)])
        J1_ax = np.column_stack([extract_all_protocols(J1_ax_u[l], protos)[protocol] for l in range(16)])
        J1_zl = np.column_stack([extract_all_protocols(J1_zl_u[l], protos)[protocol] for l in range(16)])
        J2_th = np.column_stack([extract_all_protocols(J2_th_u[l], protos)[protocol] for l in range(16)])
        J2_ax = np.column_stack([extract_all_protocols(J2_ax_u[l], protos)[protocol] for l in range(16)])
        J2_zl = np.column_stack([extract_all_protocols(J2_zl_u[l], protos)[protocol] for l in range(16)])

        # Candidate lesion centers near the belt plane inside ROI
        roi_xyz = adj.brain_xyz
        z_ok = np.abs(roi_xyz[:, 2] - z_belt_mm) <= (20.0 if mode != "thorax" else 28.0)
        cand_xyz = roi_xyz[z_ok]
        if len(cand_xyz) < 10:
            cand_xyz = roi_xyz

        n_pos = int(round(0.65 * n_per_subject))
        sig_noise1 = float(np.linalg.norm(v1_ref)) * (10.0 ** (-snr_db / 20.0)) / np.sqrt(2 * len(v1_ref))
        sig_noise2 = float(np.linalg.norm(v2_ref)) * (10.0 ** (-snr_db / 20.0)) / np.sqrt(2 * len(v2_ref))

        for k in range(n_per_subject):
            is_pos = k < n_pos
            d_th_deg = float(rng.normal(0.0, 0.25))
            d_z_mm = float(rng.normal(0.0, 0.50))
            zl_rel = float(rng.normal(0.0, 0.015))

            # Random per-electrode shift + contact perturbation
            d_th_vec = np.deg2rad(d_th_deg) * rng.normal(0.0, 1.0, size=16)
            d_z_vec = d_z_mm * rng.normal(0.0, 1.0, size=16)
            d_zl_vec = zl_rel * rng.normal(0.0, 1.0, size=16)

            dv1 = J1_th @ d_th_vec + J1_ax @ d_z_vec + J1_zl @ (Z1_NOM * d_zl_vec)
            dv2 = J2_th @ d_th_vec + J2_ax @ d_z_vec + J2_zl @ (Z2_NOM * d_zl_vec)

            if is_pos:
                # Pick a valid ROI center with non-zero radius from center_xy
                for _ in range(20):
                    c = cand_xyz[int(rng.integers(0, len(cand_xyz)))]
                    rx_c = float(c[0] - center_xy[0])
                    ry_c = float(c[1] - center_xy[1])
                    if np.hypot(rx_c, ry_c) >= 10.0:
                        break
                diam = float(rng.uniform(diam_range[0], diam_range[1]))
                bidx = adj.sphere_brain_indices(c, diam)
                if len(bidx) == 0:
                    bidx = np.array([int(np.argmin(np.sum((roi_xyz - c) ** 2, axis=1)))], dtype=np.int32)
                dv1_d, dv2_d = adj.predict_mw_born(bidx, g1_l, g2_l)
                dv1 = dv1 + dv1_d[protocol]
                dv2 = dv2 + dv2_d[protocol]

                ang_deg = float(np.degrees(np.arctan2(c[1] - center_xy[1], c[0] - center_xy[0])) % 360.0)
                sec = int(ang_deg // 45.0) % 8
                xyzr = np.array([c[0], c[1], c[2], 0.5 * diam], dtype=np.float64)
                msk = _rasterize_mask_slice(xs, ys, c[0], c[1], 0.5 * diam, (48, 48))
                y_b = 1
            else:
                sec = -1
                xyzr = np.zeros(4, dtype=np.float64)
                msk = np.zeros((48, 48), dtype=np.uint8)
                y_b = 0

            n1 = sig_noise1 * (rng.normal(size=len(v1_ref)) + 1j * rng.normal(size=len(v1_ref)))
            n2 = sig_noise2 * (rng.normal(size=len(v2_ref)) + 1j * rng.normal(size=len(v2_ref)))

            V10_list.append(v1_ref + dv1 + n1)
            V100_list.append(v2_ref + dv2 + n2)
            ybin_list.append(y_b)
            sec8_list.append(sec)
            xyzr_list.append(xyzr)
            mask_list.append(msk)
            shift_list.append([d_th_deg, d_z_mm, 1.0 + zl_rel])
            sid_list.append(sid)

    ds = Gate0Dataset(
        V_10k=np.vstack(V10_list),
        V_100k=np.vstack(V100_list),
        V_ref_10k=np.vstack(Vref10_list),
        V_ref_100k=np.vstack(Vref100_list),
        label_bin=np.asarray(ybin_list, dtype=np.int64),
        sector8=np.asarray(sec8_list, dtype=np.int64),
        lesion_xyz_r=np.vstack(xyzr_list),
        mask_3d=np.stack(mask_list, axis=0),
        anatomy_slice=anatomy_slice_ref,
        meta_shift=np.asarray(shift_list, dtype=np.float64),
        subject_id=np.asarray(sid_list, dtype=np.int64),
        mode=mode,
        protocol=protocol,
        anatomy_image=anatomy_image_ref,
        extent_mm=extent_mm_ref,
        provenance=provenance,
    )
    dt = time.perf_counter() - t0
    print(
        f"[Gate 0 | {mode:9s}] N={ds.n_samples} M={ds.n_channels} subjects={n_subjects} "
        f"pos={int(ds.label_bin.sum())} time={dt:.2f}s ({provenance})"
    )
    return ds


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gate 0 3D multi-area fdEIT datasets.")
    parser.add_argument("--mode", default="all", choices=("all", "cranial", "extremity", "thorax"))
    parser.add_argument("--n-subjects", type=int, default=5)
    parser.add_argument("--n-per-subject", type=int, default=80)
    parser.add_argument("--protocol", default="opp_unique_d8", choices=("opp_unique_d8", "skip5_d6"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eidors_pipeline" / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    modes = ("cranial", "extremity", "thorax") if args.mode == "all" else (args.mode,)
    for m in modes:
        ds = generate_mode_dataset(
            m,
            n_subjects=args.n_subjects,
            n_per_subject=args.n_per_subject,
            protocol=args.protocol,
            seed=args.seed,
        )
        out_path = save_gate0_npz(args.out_dir / f"{m}_gate0.npz", ds)
        print(f"  -> saved {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
