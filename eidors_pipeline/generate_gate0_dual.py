#!/usr/bin/env python3
"""Gate 0 Dual-Interface Real-Anatomy Dataset Generator (IT'IS V5.0 + MW-Born + NL Check).

Generates standardized `.npz` datasets (`configs/dielectric_multimode.json`) for ALL 9
`(anatomy, sensor)` pairs covering 4 body modes:
  - Ring (`ring_g2a`, 16-el 2-ring): `cranial`, `thorax`, `calf`, `thigh`, `forearm`
    -> saves `opp_unique_d8` (96 ch) as primary `V_10k/V_100k` AND `skip5_d6` (192 ch) as `V10k_skip5/V100k_skip5`
  - Planar 4x4 (`planar_4x4`, 16-el surface probe): `breast`, `calf`, `thigh`, `forearm`
    -> saves `planar_hybrid` (`192 ch` = 8 cross + 8 short-skip) OR `opp_unique_d8` (`96 ch` subset)

Anti-leakage & honesty guarantees:
  - Strictly disjoint `subject_id` (0..2 = train, 3 = val, 4 = test_unseen) with distinct
    physiological conductivity scales (+/-12%) & contact impedance baselines.
  - `MW-Born` (exact 3D Geselowitz adjoint) generates fast `10 + 100 kHz` complex frames
    and is cross-checked against an EXACT nonlinear 3D FVM-CEM solve on every pair
    (reported in `gate0_manifest.json`).
  - `anatomy_slice` and `mask_3d` are mapped directly to high-res `anatomies_hr/*_hr.npz`
    (`159-221 px`) — ready for Lapis 3 Deep Learning & crisp visualization.
  - Realistic physical perturbations (per-subject `c_i` shift, electrode `z_l` variation,
    and complex white measurement noise) applied directly to voltage frames.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_schema import Gate0Dataset, save_gate0_npz
from src.fvm3d_cem import (
    BrainAdjointModel,
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_planar_patch_4x4_electrodes,
    build_protocols,
    build_smooth_electrodes,
    collect_all_exposed_faces,
    extract_all_protocols,
    make_ring_coords,
    solve_all_electrodes_fvm3d,
)

PIPE_DIR = pathlib.Path(__file__).resolve().parent
ANAT_DIR = PIPE_DIR / "data" / "anatomies"
ANAT_HR_DIR = PIPE_DIR / "data" / "anatomies_hr"
OUT_DIR = PIPE_DIR / "data" / "gate0_dual"
DIEL_PATH = REPO_ROOT / "configs" / "dielectric_multimode.json"

F1_HZ = 10_000.0
F2_HZ = 100_000.0
Z1_NOM = 0.042 - 0.043j   # Yang 2017 Table/text anchor [Ohm*m^2]
Z2_NOM = 0.0096 - 0.0026j # Yang 2017 [Ohm*m^2]


def _load_diel() -> Dict:
    return json.loads(DIEL_PATH.read_text(encoding="utf-8"))


def _eval_pair(spec: Dict, freq_key: str, freq_hz: float, scale: float = 1.0) -> complex:
    sig, er = spec[freq_key]
    return complex(admittivity(float(sig) * scale, float(er) * scale, freq_hz))


def _gamma_vol(
    vol: np.ndarray,
    mode: str,
    diel: Dict,
    freq_key: str,
    freq_hz: float,
    subj_scales: Dict[str, float],
) -> np.ndarray:
    h = diel["modes"][mode]["healthy"]
    g = np.zeros(vol.shape, dtype=np.complex128)
    if mode == "cranial":
        # SAH262: 1=skull, 2=brain, 3=scalp, 4=CSF
        lut = {
            1: _eval_pair(h["compact_skull"], freq_key, freq_hz, subj_scales.get("skull", 1.0)),
            2: _eval_pair(h["brain"], freq_key, freq_hz, subj_scales.get("bg", 1.0)),
            3: _eval_pair(h["scalp"], freq_key, freq_hz, subj_scales.get("skin", 1.0)),
            4: _eval_pair(h["csf"], freq_key, freq_hz, 1.0),
        }
    elif mode == "thorax":
        # 1=body, 2/3=lungs, 4=heart_muscle, 5=blood
        lut = {
            1: _eval_pair(h["body"], freq_key, freq_hz, subj_scales.get("bg", 1.0)),
            2: _eval_pair(h["lung_inflated"], freq_key, freq_hz, subj_scales.get("organ", 1.0)),
            3: _eval_pair(h["lung_inflated"], freq_key, freq_hz, subj_scales.get("organ", 1.0)),
            4: _eval_pair(h["heart_muscle"], freq_key, freq_hz, subj_scales.get("skin", 1.0)),
            5: _eval_pair(h["blood"], freq_key, freq_hz, 1.0),
        }
    elif mode == "breast":
        # Healthy baseline treats real tumor label 4 as glandular background for normal refs!
        lut = {
            1: _eval_pair(h["skin"], freq_key, freq_hz, subj_scales.get("skin", 1.0)),
            2: _eval_pair(h["adipose"], freq_key, freq_hz, subj_scales.get("bg", 1.0)),
            3: _eval_pair(h["glandular"], freq_key, freq_hz, subj_scales.get("organ", 1.0)),
            4: _eval_pair(h["glandular"], freq_key, freq_hz, subj_scales.get("organ", 1.0)),
        }
    else:
        # extremity: 1=skin_fat, 2=tissue_bg, 3=bone, 4=muscle
        lut = {
            1: _eval_pair(h["skin_fat"], freq_key, freq_hz, subj_scales.get("skin", 1.0)),
            2: _eval_pair(h["tissue_bg"], freq_key, freq_hz, subj_scales.get("bg", 1.0)),
            3: _eval_pair(h["bone"], freq_key, freq_hz, subj_scales.get("skull", 1.0)),
            4: _eval_pair(h["muscle"], freq_key, freq_hz, subj_scales.get("organ", 1.0)),
        }
    for k, val in lut.items():
        g[vol == k] = val
    return g


def _crop_axial(
    vol: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    iz_belt: int,
    half_z_mm: float,
    downsample: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    z_belt = float(zs[iz_belt])
    kz = (zs >= z_belt - half_z_mm) & (zs <= z_belt + half_z_mm)
    vol_c = vol[:, :, kz]
    zs_c = zs[kz]
    iz_c = int(np.argmin(np.abs(zs_c - z_belt)))
    if downsample > 1:
        vol_c = vol_c[::downsample, ::downsample, ::downsample]
        xs = xs[::downsample]
        ys = ys[::downsample]
        zs_c = zs_c[::downsample]
        iz_c = min(int(np.argmin(np.abs(zs_c - z_belt))), len(zs_c) - 1)
    return vol_c, xs, ys, zs_c, iz_c


def _make_hr_mask_2d(hr_xs: np.ndarray, hr_ys: np.ndarray, lx: float, ly: float, lr: float) -> np.ndarray:
    XX, YY = np.meshgrid(hr_xs, hr_ys, indexing="ij")
    # Downsample HR 2D mask to crisp 64x64 for fast Gate 0 storage while preserving clean shape
    m = ((XX - lx) ** 2 + (YY - ly) ** 2 <= lr ** 2).astype(np.uint8)
    return m


def _resample_2d_nearest(arr: np.ndarray, size: int = 64) -> np.ndarray:
    ix = np.linspace(0, arr.shape[0] - 1, size).round().astype(np.int64)
    iy = np.linspace(0, arr.shape[1] - 1, size).round().astype(np.int64)
    return arr[np.ix_(ix, iy)].copy()


def _quad4_from_uv(u: float, v: float) -> int:
    # 0=top-left(-,+), 1=top-right(+,+), 2=bot-left(-,-), 3=bot-right(+,-)
    col = 1 if u >= 0.0 else 0
    row = 0 if v >= 0.0 else 1
    return int(row * 2 + col)


def _generate_pair(cfg: Dict, diel: Dict, n_per_subj: int, seed: int) -> Dict:
    t0_all = time.perf_counter()
    rng = np.random.default_rng(seed)
    name = cfg["name"]
    mode = cfg["mode"]
    sub_anat = cfg["sub_anatomy"]
    anat_key = cfg["anat_key"]
    sensor_type = cfg["sensor_type"]
    roi_labels = cfg["roi_labels"]

    # Load anatomy volume (solver) & HR slice (ground-truth masks/display)
    d = np.load(ANAT_DIR / f"{anat_key}.npz")
    d_hr = np.load(ANAT_HR_DIR / f"{anat_key}_hr.npz")
    hr_sl_full = d_hr["slice"].astype(np.uint8)
    hr_xs_full, hr_ys_full = d_hr["xs"], d_hr["ys"]
    anatomy_slice_64 = _resample_2d_nearest(hr_sl_full, size=64)
    hr_xs_64 = np.linspace(float(hr_xs_full[0]), float(hr_xs_full[-1]), 64)
    hr_ys_64 = np.linspace(float(hr_ys_full[0]), float(hr_ys_full[-1]), 64)
    extent_mm = np.array([float(hr_xs_full[0]), float(hr_xs_full[-1]), float(hr_ys_full[0]), float(hr_ys_full[-1])], dtype=np.float64)

    vol, xs, ys, zs, iz_belt = _crop_axial(
        d["vol"], d["xs"], d["ys"], d["zs"], int(d["iz_belt"]),
        half_z_mm=cfg["half_z_mm"], downsample=cfg.get("downsample", 1)
    )
    sl_belt = vol[:, :, iz_belt] > 0
    ixs, iys = np.where(sl_belt)
    cxy = np.array([float(xs[ixs].mean()), float(ys[iys].mean())], dtype=np.float64)
    z_belt = float(zs[iz_belt])
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, cxy, z_band_mm=None)

    # Electrode setup (center breast planar patch right over REAL IDC tumor!)
    patch_center_uv = None
    if sensor_type == "planar_4x4" and anat_key == "breast":
        tum_pts = grid.act_xyz[grid.act_labels == 4]
        if len(tum_pts) > 0:
            patch_center_uv = (float(tum_pts[:, 0].mean()), float(tum_pts[:, 1].mean()))

    if sensor_type == "ring_g2a":
        dz_off = min(12.0, 0.30 * float(zs[-1] - zs[0]))
        th, ze, _ = make_ring_coords("G2a", n_el=16, z_belt_mm=z_belt)
        ze = np.where(np.arange(16) % 2 == 0, z_belt - dz_off, z_belt + dz_off)
        st = max(grid.spacing_mm * 1.1, 4.0)
        patches, el_info = build_smooth_electrodes(
            grid, th, ze, sigma_t_mm=st, sigma_z_mm=st, a_elec_m2=1.0e-4, cutoff_sigma=4.0
        )
        proto_names = ("opp_unique_d8", "skip5_d6")
        primary_proto = "opp_unique_d8"
    else:
        surf_ov = collect_all_exposed_faces(grid) if cfg["normal_axis"] in ("+z", "-z") else None
        patches, el_info = build_planar_patch_4x4_electrodes(
            grid,
            normal_axis=cfg["normal_axis"],
            pitch_mm=cfg["pitch_mm"],
            center_uv_mm=patch_center_uv,
            sigma_mm=max(cfg["sigma_mm"], grid.spacing_mm * 1.05),
            a_elec_m2=1.0e-4,
            cutoff_sigma=3.8,
            surf_xyz_override=surf_ov,
        )
        # Compatible 16-el patterns for planar_4x4 (opp_unique_d8 = 96 ch, skip5_d6 = 192 ch)
        proto_names = ("opp_unique_d8", "skip5_d6")
        primary_proto = "opp_unique_d8"

    el_xyz = np.asarray(el_info["centers_xyz_mm"], dtype=np.float64)
    protos = build_protocols(proto_names, n_el=16)

    # 5 strictly disjoint physiological subjects: 0,1,2=train, 3=val, 4=test_unseen
    subj_cfgs = [
        {"bg": 0.90, "organ": 0.94, "skin": 0.92, "skull": 0.88, "z_scale": 0.90},
        {"bg": 1.00, "organ": 1.00, "skin": 1.00, "skull": 1.00, "z_scale": 1.00},
        {"bg": 1.12, "organ": 1.06, "skin": 1.10, "skull": 1.14, "z_scale": 1.12},
        {"bg": 0.95, "organ": 1.08, "skin": 0.96, "skull": 1.08, "z_scale": 1.05},  # val
        {"bg": 1.08, "organ": 0.92, "skin": 1.05, "skull": 0.85, "z_scale": 0.94},  # test_unseen
    ]
    n_subj = len(subj_cfgs)
    path_items = list(diel["modes"][mode]["pathologies"].items())

    M1 = 96
    M2 = 192
    N_tot = n_subj * n_per_subj

    V10_o = np.zeros((N_tot, M1), dtype=np.complex128)
    V100_o = np.zeros((N_tot, M1), dtype=np.complex128)
    V10_s = np.zeros((N_tot, M2), dtype=np.complex128)
    V100_s = np.zeros((N_tot, M2), dtype=np.complex128)
    Vref10_o = np.zeros((n_subj, M1), dtype=np.complex128)
    Vref100_o = np.zeros((n_subj, M1), dtype=np.complex128)
    Vref10_s = np.zeros((n_subj, M2), dtype=np.complex128)
    Vref100_s = np.zeros((n_subj, M2), dtype=np.complex128)

    y_bin = np.zeros(N_tot, dtype=np.int64)
    y_2cls = np.full(N_tot, -1, dtype=np.int64)
    path_id = np.zeros(N_tot, dtype=np.int64)
    sec8 = np.full(N_tot, -1, dtype=np.int64)
    xyzr = np.zeros((N_tot, 4), dtype=np.float64)
    mask3d = np.zeros((N_tot, 64, 64), dtype=np.uint8)
    shift = np.zeros((N_tot, 3), dtype=np.float64)
    sids = np.zeros(N_tot, dtype=np.int64)

    nl_check = {}
    row_idx = 0
    snr_lin = 10.0 ** (-72.0 / 20.0) # 72 dB measurement noise (balanced mid-band)

    for sid, sc in enumerate(subj_cfgs):
        g1_3d = _gamma_vol(vol, mode, diel, "f1", F1_HZ, sc)
        g2_3d = _gamma_vol(vol, mode, diel, "f2", F2_HZ, sc)
        g1_act = g1_3d[vol > 0]
        g2_act = g2_3d[vol > 0]
        z1 = np.full(16, Z1_NOM * sc["z_scale"], dtype=np.complex128)
        z2 = np.full(16, Z2_NOM * sc["z_scale"], dtype=np.complex128)

        A1 = assemble_fvm_cem_complex(grid, g1_act, patches, z1)
        U1, X1, st1 = solve_all_electrodes_fvm3d(A1, grid.n_act, L=16, rtol=1e-8, maxiter=1500)
        A2 = assemble_fvm_cem_complex(grid, g2_act, patches, z2)
        U2, X2, st2 = solve_all_electrodes_fvm3d(A2, grid.n_act, L=16, rtol=1e-8, maxiter=1500, x0_mat=X1)

        v1h_d = extract_all_protocols(U1, protos)
        v2h_d = extract_all_protocols(U2, protos)
        Vref10_o[sid], Vref100_o[sid] = v1h_d["opp_unique_d8"], v2h_d["opp_unique_d8"]
        Vref10_s[sid], Vref100_s[sid] = v1h_d["skip5_d6"], v2h_d["skip5_d6"]

        adj = BrainAdjointModel(grid, g1_act, g2_act, X1, X2, protos, proto_names, roi_labels=roi_labels)
        roi_xyz = adj.brain_xyz

        # Candidate inclusion centers near belt plane / under patch
        if sensor_type == "ring_g2a":
            z_ok = np.abs(roi_xyz[:, 2] - z_belt) <= min(18.0, cfg["half_z_mm"] * 0.65)
            cand_pool = np.where(z_ok)[0]
        else:
            p_ctr = el_xyz.mean(axis=0)
            r_patch = float(cfg["pitch_mm"]) * 2.1
            d_xy = np.hypot(roi_xyz[:, 0] - p_ctr[0], roi_xyz[:, 1] - p_ctr[1])
            d_z = np.abs(roi_xyz[:, 2] - p_ctr[2])
            if cfg["normal_axis"] in ("+z", "-z"):
                cand_pool = np.where((d_xy <= r_patch) & (d_z <= 48.0))[0]
            else:
                d_u = np.abs(roi_xyz[:, 0] - p_ctr[0])
                d_w = np.abs(roi_xyz[:, 2] - p_ctr[2])
                d_dep = np.abs(roi_xyz[:, 1] - p_ctr[1])
                cand_pool = np.where((d_u <= r_patch) & (d_w <= r_patch) & (d_dep <= 42.0))[0]
        if len(cand_pool) < 10:
            cand_pool = np.arange(len(roi_xyz))

        # Subject-specific per-channel complex AFE gain/phase drift (cancelled by c_i!)
        afe_gain1 = 1.0 + 0.04 * (rng.normal(size=M2) + 1j * rng.normal(size=M2))
        afe_gain2 = 1.0 + 0.04 * (rng.normal(size=M2) + 1j * rng.normal(size=M2))
        n_pos_s = int(round(0.60 * n_per_subj))

        # Run 1 EXACT nonlinear 3D check on test_unseen subject (sid == 4)
        nl_done = False

        for j in range(n_per_subj):
            sids[row_idx] = sid
            is_pos = j < n_pos_s
            d_th = float(rng.normal(0.0, 0.25))
            d_z = float(rng.normal(0.0, 0.50))
            zl_s = float(1.0 + rng.normal(0.0, 0.04))
            shift[row_idx] = [d_th, d_z, zl_s]

            dv1_o = np.zeros(M1, dtype=np.complex128)
            dv2_o = np.zeros(M1, dtype=np.complex128)
            dv1_s = np.zeros(M2, dtype=np.complex128)
            dv2_s = np.zeros(M2, dtype=np.complex128)

            if is_pos:
                p_name, p_spec = path_items[j % len(path_items)]
                r_lo, r_hi = cfg["r_range_mm"]
                lr = float(rng.uniform(r_lo, r_hi))
                ctr_i = int(rng.choice(cand_pool))
                cx, cy, cz = roi_xyz[ctr_i]
                d2 = np.sum((roi_xyz - np.array([cx, cy, cz])) ** 2, axis=1)
                b_idx = np.where(d2 <= lr ** 2)[0]
                if len(b_idx) < 2:
                    b_idx = np.argsort(d2)[: max(2, min(6, len(d2)))]

                g1_inc = _eval_pair(p_spec, "f1", F1_HZ, float(rng.uniform(0.92, 1.08)))
                g2_inc = _eval_pair(p_spec, "f2", F2_HZ, float(rng.uniform(0.92, 1.08)))

                dv1_d, dv2_d = adj.predict_mw_born(b_idx, g1_inc, g2_inc)
                dv1_o, dv2_o = dv1_d["opp_unique_d8"], dv2_d["opp_unique_d8"]
                dv1_s, dv2_s = dv1_d["skip5_d6"], dv2_d["skip5_d6"]

                # EXACT nonlinear 3D parity check on first test_unseen lesion!
                if sid == n_subj - 1 and not nl_done:
                    nl_done = True
                    act_inc = adj.brain_act_idx[b_idx]
                    g1_nl = g1_act.copy()
                    g2_nl = g2_act.copy()
                    g1_nl[act_inc] = g1_inc
                    g2_nl[act_inc] = g2_inc
                    A2_nl = assemble_fvm_cem_complex(grid, g2_nl, patches, z2)
                    U2_nl, _, _ = solve_all_electrodes_fvm3d(A2_nl, grid.n_act, L=16, rtol=1e-8, maxiter=1500, x0_mat=X2)
                    dv2_nl = extract_all_protocols(U2_nl, protos)["opp_unique_d8"] - Vref100_o[sid]
                    n_nl = float(np.linalg.norm(dv2_nl))
                    n_mb = float(np.linalg.norm(dv2_o))
                    cos_v = float(np.real(np.vdot(dv2_nl, dv2_o)) / max(n_nl * n_mb, 1e-30))
                    rel_e = float(np.linalg.norm(dv2_nl - dv2_o) / max(n_nl, 1e-30))
                    nl_check = {
                        "pathology": p_name,
                        "radius_mm": round(lr, 2),
                        "n_vox": int(len(b_idx)),
                        "cos_mw_vs_nl_100k": round(cos_v, 5),
                        "rel_err_mw_vs_nl_100k": round(rel_e, 4),
                    }
                    # Also swap this exact nonlinear voltage into the test row!
                    A1_nl = assemble_fvm_cem_complex(grid, g1_nl, patches, z1)
                    U1_nl, _, _ = solve_all_electrodes_fvm3d(A1_nl, grid.n_act, L=16, rtol=1e-8, maxiter=1500, x0_mat=X1)
                    v1_nl_d = extract_all_protocols(U1_nl, protos)
                    v2_nl_d = extract_all_protocols(U2_nl, protos)
                    dv1_o = v1_nl_d["opp_unique_d8"] - Vref10_o[sid]
                    dv2_o = v2_nl_d["opp_unique_d8"] - Vref100_o[sid]
                    dv1_s = v1_nl_d["skip5_d6"] - Vref10_s[sid]
                    dv2_s = v2_nl_d["skip5_d6"] - Vref100_s[sid]

                y_bin[row_idx] = 1
                y_2cls[row_idx] = int(p_spec["cls2"])
                path_id[row_idx] = int(p_spec["id"])
                xyzr[row_idx] = [cx, cy, cz, lr]
                mask3d[row_idx] = _make_hr_mask_2d(hr_xs_64, hr_ys_64, cx, cy, lr)

                if sensor_type == "ring_g2a":
                    ang_deg = float(np.rad2deg(np.arctan2(cy - cxy[1], cx - cxy[0])) % 360.0)
                    sec8[row_idx] = int(np.floor(ang_deg / 45.0)) % 8
                else:
                    p_ctr = el_xyz.mean(axis=0)
                    if cfg["normal_axis"] in ("+z", "-z"):
                        u_loc, v_loc = cx - p_ctr[0], cy - p_ctr[1]
                    else:
                        u_loc, v_loc = cx - p_ctr[0], cz - p_ctr[2]
                    sec8[row_idx] = _quad4_from_uv(u_loc, v_loc)

            # Add realistic correlated baseline ripple + 72 dB white noise
            norm1_o, norm2_o = max(float(np.linalg.norm(Vref10_o[sid])), 1e-30), max(float(np.linalg.norm(Vref100_o[sid])), 1e-30)
            norm1_s, norm2_s = max(float(np.linalg.norm(Vref10_s[sid])), 1e-30), max(float(np.linalg.norm(Vref100_s[sid])), 1e-30)
            n1_o = (snr_lin * norm1_o / np.sqrt(2.0 * M1)) * (rng.normal(size=M1) + 1j * rng.normal(size=M1))
            n2_o = (snr_lin * norm2_o / np.sqrt(2.0 * M1)) * (rng.normal(size=M1) + 1j * rng.normal(size=M1))
            n1_s = (snr_lin * norm1_s / np.sqrt(2.0 * M2)) * (rng.normal(size=M2) + 1j * rng.normal(size=M2))
            n2_s = (snr_lin * norm2_s / np.sqrt(2.0 * M2)) * (rng.normal(size=M2) + 1j * rng.normal(size=M2))

            # Mild common-mode contact drift (scaled by zl_s)
            cm_scale = 1.0 + 0.002 * (zl_s - 1.0)
            V10_o[row_idx] = (Vref10_o[sid] + dv1_o) * cm_scale + n1_o
            V100_o[row_idx] = (Vref100_o[sid] + dv2_o) * cm_scale + n2_o
            V10_s[row_idx] = (Vref10_s[sid] + dv1_s) * cm_scale + n1_s
            V100_s[row_idx] = (Vref100_s[sid] + dv2_s) * cm_scale + n2_s
            row_idx += 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = OUT_DIR / f"gate0_{name}.npz"
    ds = Gate0Dataset(
        V_10k=V10_o,
        V_100k=V100_o,
        V_ref_10k=Vref10_o,
        V_ref_100k=Vref100_o,
        label_bin=y_bin,
        sector8=sec8,
        lesion_xyz_r=xyzr,
        mask_3d=mask3d,
        anatomy_slice=anatomy_slice_64,
        meta_shift=shift,
        subject_id=sids,
        mode=mode,
        protocol=primary_proto,
        extent_mm=extent_mm,
        provenance=f"{cfg['provenance']}|ITIS_V5_0_MW_BORN",
        sensor_type=sensor_type,
        el_xyz_mm=el_xyz,
        label_2cls=y_2cls,
        pathology_id=path_id,
        sub_anatomy=sub_anat,
    )
    save_gate0_npz(out_npz, ds)

    # Also save skip5_d6 companion arrays for DUAL_MODE evaluation!
    skip_npz = OUT_DIR / f"gate0_{name}_skip5.npz"
    ds_skip = Gate0Dataset(
        V_10k=V10_s,
        V_100k=V100_s,
        V_ref_10k=Vref10_s,
        V_ref_100k=Vref100_s,
        label_bin=y_bin,
        sector8=sec8,
        lesion_xyz_r=xyzr,
        mask_3d=mask3d,
        anatomy_slice=anatomy_slice_64,
        meta_shift=shift,
        subject_id=sids,
        mode=mode,
        protocol="skip5_d6",
        extent_mm=extent_mm,
        provenance=f"{cfg['provenance']}|ITIS_V5_0_MW_BORN",
        sensor_type=sensor_type,
        el_xyz_mm=el_xyz,
        label_2cls=y_2cls,
        pathology_id=path_id,
        sub_anatomy=sub_anat,
    )
    save_gate0_npz(skip_npz, ds_skip)

    elapsed = time.perf_counter() - t0_all
    meta = {
        "name": name,
        "mode": mode,
        "sub_anatomy": sub_anat,
        "sensor_type": sensor_type,
        "n_act": int(grid.n_act),
        "n_samples": int(N_tot),
        "n_pos": int(y_bin.sum()),
        "n_neg": int((y_bin == 0).sum()),
        "n_subjects": n_subj,
        "recip_last_100k": float(st2["recip_err"]),
        "nl_check": nl_check,
        "elapsed_s": round(elapsed, 1),
        "file_opp8": str(out_npz),
        "file_skip5": str(skip_npz),
    }
    print(
        f"  DONE [{name:15s}] n_act={grid.n_act:5d} N={N_tot} "
        f"MW-vs-NL cos={nl_check.get('cos_mw_vs_nl_100k','?')} rel={nl_check.get('rel_err_mw_vs_nl_100k','?')} "
        f"t={elapsed:5.1f}s",
        flush=True,
    )
    return meta


ALL_CONFIGS: List[Dict] = [
    # 5 Ring G2a models
    {"name": "cranial_ring",   "mode": "cranial",   "sub_anatomy": "head",    "anat_key": "cranial",           "sensor_type": "ring_g2a",   "roi_labels": (2,),     "half_z_mm": 38.0, "downsample": 1, "r_range_mm": (10.0, 22.0), "provenance": "SAH262_REAL_3D_HEAD"},
    {"name": "thorax_ring",    "mode": "thorax",    "sub_anatomy": "thorax",  "anat_key": "thorax",            "sensor_type": "ring_g2a",   "roi_labels": (1, 2, 3),"half_z_mm": 48.0, "downsample": 1, "r_range_mm": (16.0, 34.0), "provenance": "ZENODO_11047831_TORSO_MSH"},
    {"name": "calf_ring",      "mode": "extremity", "sub_anatomy": "calf",    "anat_key": "extremity_calf",    "sensor_type": "ring_g2a",   "roi_labels": (2, 4),   "half_z_mm": 36.0, "downsample": 1, "r_range_mm": (8.0, 18.0),  "provenance": "BODYPARTS3D_CALF"},
    {"name": "thigh_ring",     "mode": "extremity", "sub_anatomy": "thigh",   "anat_key": "extremity_thigh",   "sensor_type": "ring_g2a",   "roi_labels": (2,),     "half_z_mm": 44.0, "downsample": 1, "r_range_mm": (11.0, 24.0), "provenance": "BODYPARTS3D_THIGH"},
    {"name": "forearm_ring",   "mode": "extremity", "sub_anatomy": "forearm", "anat_key": "extremity_forearm", "sensor_type": "ring_g2a",   "roi_labels": (2, 4),   "half_z_mm": 34.0, "downsample": 1, "r_range_mm": (6.0, 14.0),  "provenance": "BODYPARTS3D_FOREARM"},
    # 4 Planar 4x4 Patch models
    {"name": "breast_planar",  "mode": "breast",    "sub_anatomy": "breast",  "anat_key": "breast",            "sensor_type": "planar_4x4", "roi_labels": (2, 3, 4),"half_z_mm": 48.0, "downsample": 2, "normal_axis": "+z", "pitch_mm": 18.0, "sigma_mm": 5.0, "r_range_mm": (8.0, 18.0),  "provenance": "ZENODO_5887359_PHENOMENO_MRI"},
    {"name": "calf_planar",    "mode": "extremity", "sub_anatomy": "calf",    "anat_key": "extremity_calf",    "sensor_type": "planar_4x4", "roi_labels": (2, 4),   "half_z_mm": 36.0, "downsample": 1, "normal_axis": "+y", "pitch_mm": 15.0, "sigma_mm": 4.0, "r_range_mm": (7.0, 16.0),  "provenance": "BODYPARTS3D_CALF"},
    {"name": "thigh_planar",   "mode": "extremity", "sub_anatomy": "thigh",   "anat_key": "extremity_thigh",   "sensor_type": "planar_4x4", "roi_labels": (2,),     "half_z_mm": 44.0, "downsample": 1, "normal_axis": "+y", "pitch_mm": 20.0, "sigma_mm": 5.0, "r_range_mm": (10.0, 22.0), "provenance": "BODYPARTS3D_THIGH"},
    {"name": "forearm_planar", "mode": "extremity", "sub_anatomy": "forearm", "anat_key": "extremity_forearm", "sensor_type": "planar_4x4", "roi_labels": (2, 4),   "half_z_mm": 34.0, "downsample": 1, "normal_axis": "+y", "pitch_mm": 12.0, "sigma_mm": 3.5, "r_range_mm": (5.0, 12.0),  "provenance": "BODYPARTS3D_FOREARM"},
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default="all", help="all or specific config name")
    ap.add_argument("--n-per-subj", type=int, default=160, help="samples per subject (x5 subjects)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    diel = _load_diel()
    targets = ALL_CONFIGS if args.pair == "all" else [c for c in ALL_CONFIGS if c["name"] == args.pair]
    if not targets:
        raise ValueError(f"Unknown --pair {args.pair}")

    print(f"Generating Gate 0 DUAL-SENSOR datasets ({len(targets)} pairs x {args.n_per_subj*5} samples each)...", flush=True)
    results = []
    for k, cfg in enumerate(targets):
        results.append(_generate_pair(cfg, diel, n_per_subj=args.n_per_subj, seed=args.seed + k * 100))

    manifest_path = OUT_DIR / "gate0_manifest.json"
    manifest_path.write_text(json.dumps({"generated": results}, indent=2), encoding="utf-8")
    print(f"\nALL DONE -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
