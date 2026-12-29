"""Shared parametric 3D 4-layer FVM-CEM head builder, dielectric loader & TinyML helpers.

PHYSICAL SCOPE:
  - 3D_PARAMETRIC_4LAYER_FVM_CEM (voxel spacing 5.0 mm; WWU DUNEuro 3888381 .msh NOT_PRESENT_LOCALLY)
  - SYNTHETIC_MULTI_ANATOMY_PROXIES
  - hem_clot: sigma=0.07942 S/m (Yang 2016/2017); eps_r=5000.0 PARAMETRIC_PLACEHOLDER
  - gbm, edema: PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK
  - scalp: Gabriel 1996c 'muscle' proxy
  - ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL, DESKTOP_CPU_TIMING_ONLY

Read-only reuse of `src/` and `eit_audit/stage3d_opsiC_pperp_spec_cal_circcnn/scripts/opsiC_common.py`.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OPSI_C_SCRIPTS = ROOT / "eit_audit" / "stage3d_opsiC_pperp_spec_cal_circcnn" / "scripts"
OPSI_B_SCRIPTS = ROOT / "eit_audit" / "stage3d_multi_anatomy_bias_audit" / "scripts"
for p in (ROOT, OPSI_C_SCRIPTS, OPSI_B_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from opsiC_common import (
    SharedEquivCircCNN,
    TinyMLP,
    conformal_quantile,
    extract_baseline_proxies,
    make_ring_tensor,
    verify_shared_circcnn,
)
from src.fvm3d_cem import (
    FVM3DGrid,
    admittivity,
    build_fvm_grid,
    make_g2a_coords,
)
from src.protocols import build_rel_order_index
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    build_polar_grid_projector,
    build_weighted_tikh_svd,
)

DIEL_PATH = ROOT / "configs" / "dielectric_params.json"
LBL_AIR, LBL_SCALP, LBL_SKULL, LBL_CSF, LBL_BRAIN = 0, 1, 2, 3, 5
PROTOCOLS = ("opp_unique_d8", "skip5_d6")
SPACING_MM = 5.0
Z_HEIGHT_NOM_MM = 112.0


@dataclass(frozen=True)
class Head3DSpec:
    shape_id: str
    split: str
    a_mm: float
    b_mm: float
    c2: float
    s2: float
    c3: float
    s3: float
    t_scalp_mm: float
    t_skull_mm: float
    t_csf_mm: float
    sk2: float
    ss2: float
    rot_deg: float
    z_height_mm: float = Z_HEIGHT_NOM_MM
    si_taper: float = 0.18
    z_belt_offset_mm: float = 0.0
    dz_ring_mm: float = 24.0
    wm_scale: float = 1.0
    skull_scale: float = 1.0
    scalp_scale: float = 1.0
    csf_scale: float = 1.0
    z_scale: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_dielectric_config() -> dict:
    d = json.loads(DIEL_PATH.read_text(encoding="utf-8"))
    slot = d["dual_frequency_slots_for_phase3b"]
    t = slot["tissues"]
    cz = slot["contact_impedance_anchor_yang2017"]
    return {
        "f1": float(slot["f1_hz"]),
        "f2": float(slot["f2_hz"]),
        "z1": complex(cz["areal_z_10kHz_ohm_m2_est"][0], cz["areal_z_10kHz_ohm_m2_est"][1]),
        "z2": complex(cz["areal_z_100kHz_ohm_m2_est"][0], cz["areal_z_100kHz_ohm_m2_est"][1]),
        "bg1": {
            "scalp": (float(t["scalp"]["sigma_f1"]), float(t["scalp"]["eps_r_f1"])),
            "skull": (float(t["compact_skull"]["sigma_f1"]), float(t["compact_skull"]["eps_r_f1"])),
            "csf": (float(t["csf"]["sigma_f1"]), float(t["csf"]["eps_r_f1"])),
            "brain": (float(t["white_matter"]["sigma_f1"]), float(t["white_matter"]["eps_r_f1"])),
        },
        "bg2": {
            "scalp": (float(t["scalp"]["sigma_f2"]), float(t["scalp"]["eps_r_f2"])),
            "skull": (float(t["compact_skull"]["sigma_f2"]), float(t["compact_skull"]["eps_r_f2"])),
            "csf": (float(t["csf"]["sigma_f2"]), float(t["csf"]["eps_r_f2"])),
            "brain": (float(t["white_matter"]["sigma_f2"]), float(t["white_matter"]["eps_r_f2"])),
        },
        "lesions": {
            "hem_clot": (
                (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f1"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f1"])),
                (float(t["hemorrhage"]["clotted_blood_yang2016"]["sigma_f2"]), float(t["hemorrhage"]["clotted_blood_yang2016"]["eps_r_f2"])),
            ),
            "gbm": (
                (float(t["glioblastoma"]["sigma_f1"]), float(t["glioblastoma"]["eps_r_f1"])),
                (float(t["glioblastoma"]["sigma_f2"]), float(t["glioblastoma"]["eps_r_f2"])),
            ),
            "edema": (
                (float(t["vasogenic_edema"]["sigma_f1"]), float(t["vasogenic_edema"]["eps_r_f1"])),
                (float(t["vasogenic_edema"]["sigma_f2"]), float(t["vasogenic_edema"]["eps_r_f2"])),
            ),
        },
    }


def _si_taper_and_dome(Z: np.ndarray, z_height_mm: float, si_taper: float, z_crown_dome_mm: float = 16.0) -> np.ndarray:
    zf = Z / z_height_mm
    taper = 1.0 - si_taper * ((zf - 0.45) / 0.55) ** 2
    z_dome_start = z_height_mm - z_crown_dome_mm
    dome_scale = np.ones_like(Z)
    in_dome = Z > z_dome_start
    if np.any(in_dome):
        zd = np.clip((Z[in_dome] - z_dome_start) / z_crown_dome_mm, 0.0, 1.0)
        dome_scale[in_dome] = np.sqrt(np.maximum(1.0 - zd * zd, 0.0))
    return taper * dome_scale


def brain_radius_3d_mm(theta_rad: float | np.ndarray, z_mm: float, spec: Head3DSpec, spacing_mm: float = SPACING_MM) -> np.ndarray:
    """Analytical brain outer radius R_brain(theta, z) [mm] matching build_3d_head_grid."""
    u = np.asarray(theta_rad, dtype=np.float64) - np.deg2rad(spec.rot_deg)
    r_ell = (spec.a_mm * spec.b_mm) / np.sqrt((spec.b_mm * np.cos(u)) ** 2 + (spec.a_mm * np.sin(u)) ** 2)
    harm = 1.0 + spec.c2 * np.cos(2.0 * u) + spec.s2 * np.sin(2.0 * u) + spec.c3 * np.cos(3.0 * u) + spec.s3 * np.sin(3.0 * u)
    sc = float(_si_taper_and_dome(np.array([z_mm], dtype=np.float64), spec.z_height_mm, spec.si_taper)[0])
    r_out = r_ell * harm * sc
    t_sk = np.clip(spec.t_skull_mm * (1.0 + spec.sk2 * np.cos(2.0 * u) + spec.ss2 * np.sin(2.0 * u)), spacing_mm * 1.05, 22.0)
    t_sc = max(spec.t_scalp_mm, spacing_mm * 1.05)
    t_cs = max(spec.t_csf_mm, spacing_mm * 0.95)
    return np.maximum(r_out - t_sc - t_sk - t_cs, 20.0)


def check_skull_watertight(vol: np.ndarray, iz: int) -> int:
    sl = vol[:, :, iz]
    bad = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s0 = np.roll(sl, -dx, axis=0)
        s0 = np.roll(s0, -dy, axis=1)
        bad += int(np.sum((sl == LBL_BRAIN) & ((s0 == LBL_SCALP) | (s0 == LBL_AIR))))
    return bad


def build_3d_head_grid(spec: Head3DSpec, spacing_mm: float = SPACING_MM) -> Tuple[FVM3DGrid, np.ndarray, np.ndarray, float, int]:
    """Build parametric 4-layer 3D FVM grid + G2a staggered 2-ring electrode coordinates.

    Returns `(grid, th_rad, zs_mm, z_belt_mm, skull_viol_count)`.
    """
    pad = spacing_mm * 1.5
    max_r = max(spec.a_mm, spec.b_mm) * (1.0 + abs(spec.c2) + abs(spec.s2) + abs(spec.c3) + abs(spec.s3) + 0.05) + pad
    xs = np.arange(-max_r, max_r + 0.5 * spacing_mm, spacing_mm)
    ys = np.arange(-max_r, max_r + 0.5 * spacing_mm, spacing_mm)
    zs = np.arange(0.5 * spacing_mm, spec.z_height_mm, spacing_mm)

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    th = np.arctan2(Y, X)
    u = th - np.deg2rad(spec.rot_deg)
    R_xy = np.hypot(X, Y)

    r_ell = (spec.a_mm * spec.b_mm) / np.sqrt((spec.b_mm * np.cos(u)) ** 2 + (spec.a_mm * np.sin(u)) ** 2)
    harm = 1.0 + spec.c2 * np.cos(2.0 * u) + spec.s2 * np.sin(2.0 * u) + spec.c3 * np.cos(3.0 * u) + spec.s3 * np.sin(3.0 * u)
    sc = _si_taper_and_dome(Z, spec.z_height_mm, spec.si_taper)

    r_out = r_ell * harm * sc
    t_sk_eff = np.clip(spec.t_skull_mm * (1.0 + spec.sk2 * np.cos(2.0 * u) + spec.ss2 * np.sin(2.0 * u)), spacing_mm * 1.05, 22.0)
    t_sc_eff = max(spec.t_scalp_mm, spacing_mm * 1.05)
    t_cs_eff = max(spec.t_csf_mm, spacing_mm * 0.95)

    r_skull = np.maximum(r_out - t_sc_eff, 0.0)
    r_csf = np.maximum(r_skull - t_sk_eff, 0.0)
    r_brain = np.maximum(r_csf - t_cs_eff, 0.0)

    vol = np.zeros(X.shape, dtype=np.int32)
    vol[R_xy <= r_out] = LBL_SCALP
    vol[R_xy <= r_skull] = LBL_SKULL
    vol[R_xy <= r_csf] = LBL_CSF
    vol[R_xy <= r_brain] = LBL_BRAIN

    z_top_brain = spec.z_height_mm - (t_sc_eff + max(spec.t_skull_mm, spacing_mm) + t_cs_eff)
    vol[(Z > z_top_brain) & (vol == LBL_BRAIN)] = LBL_CSF
    vol[(Z > spec.z_height_mm - (t_sc_eff + max(spec.t_skull_mm, spacing_mm))) & (vol == LBL_CSF)] = LBL_SKULL
    vol[(Z > spec.z_height_mm - t_sc_eff) & (vol == LBL_SKULL)] = LBL_SCALP

    z_belt_mm = 0.5 * spec.z_height_mm + spec.z_belt_offset_mm
    iz_belt = int(np.argmin(np.abs(zs - z_belt_mm)))
    viol = sum(check_skull_watertight(vol, iz) for iz in range(max(0, iz_belt - 4), min(len(zs), iz_belt + 5)))
    if viol != 0:
        raise AssertionError(f"Skull watertightness violated ({viol}) in {spec.shape_id}")

    z_lo = z_belt_mm - 0.5 * spec.dz_ring_mm
    z_hi = z_belt_mm + 0.5 * spec.dz_ring_mm
    th_rad, zs_mm, _ = make_g2a_coords(n_el=16, z_lower_mm=z_lo, z_upper_mm=z_hi)
    z_band = (max(0.0, z_lo - 24.0), min(spec.z_height_mm, z_hi + 24.0))
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt=iz_belt, center_xy=(0.0, 0.0), z_band_mm=z_band)
    return grid, th_rad, zs_mm, z_belt_mm, viol


def head3d_gammas(grid: FVM3DGrid, spec: Head3DSpec, diel: dict) -> Tuple[np.ndarray, np.ndarray]:
    scales = {
        "scalp": spec.scalp_scale,
        "skull": spec.skull_scale,
        "csf": spec.csf_scale,
        "brain": spec.wm_scale,
    }
    lbl_map = [(LBL_SCALP, "scalp"), (LBL_SKULL, "skull"), (LBL_CSF, "csf"), (LBL_BRAIN, "brain")]
    out = []
    for fkey, fhz in (("bg1", diel["f1"]), ("bg2", diel["f2"])):
        bg = diel[fkey]
        sig = np.empty(grid.n_act, dtype=np.float64)
        er = np.empty(grid.n_act, dtype=np.float64)
        for lbl, nm in lbl_map:
            m = grid.act_labels == lbl
            sig[m] = bg[nm][0] * float(scales[nm])
            er[m] = bg[nm][1]
        out.append(admittivity(sig, er, fhz))
    return out[0], out[1]


def build_rel_order_maps(protos: dict) -> Dict[str, np.ndarray]:
    maps = {}
    for p in PROTOCOLS:
        pt = protos[p][0]
        maps[p] = build_rel_order_index(pt.ex_mat, pt.meas_mat, n_el=16).reshape(-1)
    return maps


def extract_rel_protocols(U_mat: np.ndarray, protos: dict, rmaps: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    from src.fvm3d_cem import extract_all_protocols
    raw = extract_all_protocols(U_mat, protos)
    return {p: raw[p][rmaps[p]] for p in PROTOCOLS}


def angle_to_sector8(x: float, y: float) -> int:
    ang = float(np.mod(np.degrees(np.arctan2(y, x)), 360.0))
    return int(np.floor(ang / 45.0)) % 8


def build_nuisance_matrix_3d_norm(
    J1_th: np.ndarray,
    J1_ax: np.ndarray,
    J1_zl: np.ndarray,
    J2_th: np.ndarray,
    J2_ax: np.ndarray,
    J2_zl: np.ndarray,
    v1_ref: np.ndarray,
    v2_ref: np.ndarray,
    z1_nom: complex,
    z2_nom: complex,
    proto_pairs: np.ndarray,
    sig_theta_rad: float = float(np.deg2rad(0.25)),
    sig_axial_mm: float = 0.5,
    sig_zl_rel: float = 0.05,
) -> np.ndarray:
    """Build normalized real-stacked `(2M, 48)` nuisance matrix `[F_th, F_ax, F_zp]` in rel-order."""
    ea, eb, ma, mb = proto_pairs[:, 0], proto_pairs[:, 1], proto_pairs[:, 2], proto_pairs[:, 3]
    L = J1_th.shape[0]

    def _ext_j(J_lll: np.ndarray) -> np.ndarray:
        # J_lll[l, meas_el, src_el] -> (M, L)
        out = np.empty((len(ea), L), dtype=np.complex128)
        for l in range(L):
            dU = J_lll[l]
            out[:, l] = (dU[ma, ea] - dU[mb, ea]) - (dU[ma, eb] - dU[mb, eb])
        return out

    c_b = (v2_ref / v1_ref)[:, None]
    n2 = float(np.linalg.norm(v2_ref))
    F_th = (_ext_j(J2_th) - c_b * _ext_j(J1_th)) * (sig_theta_rad / n2)
    F_ax = (_ext_j(J2_ax) - c_b * _ext_j(J1_ax)) * (sig_axial_mm / n2)
    F_zp = (_ext_j(J2_zl) * z2_nom - c_b * _ext_j(J1_zl) * z1_nom) * (sig_zl_rel / n2)
    M_c = np.hstack([F_th, F_ax, F_zp])
    return np.vstack([np.real(M_c), np.imag(M_c)])


def build_tinygn_3d_bundle(adj, v1_ref: np.ndarray, v2_ref: np.ndarray, proto: str, proj, a_mm: float, b_mm: float):
    """Build equal-area 8x12=96 polar ROI TinyGN bundle from 3D `BrainAdjointModel` with `s_col_ref`."""
    c_i = v2_ref / v1_ref
    n2 = float(np.linalg.norm(v2_ref))
    # adj.S1_lin/S2_lin are in std order — reorder to rel-order via caller pre-reordering!
    S1 = adj.S1_lin[proto]
    S2 = adj.S2_lin[proto]
    J_fd_c = (S2 - c_i[:, None] * S1) / n2
    J_fd_r = np.vstack([np.real(J_fd_c), np.imag(J_fd_c)])
    J_proj = proj.apply(J_fd_r.T).T

    # Polar grid projected onto XY normalized by (a_mm, b_mm)
    xy_norm = np.stack([adj.brain_xyz[:, 0] / a_mm, adj.brain_xyz[:, 1] / b_mm], axis=1)
    r_brain_n = float(np.percentile(np.hypot(xy_norm[:, 0], xy_norm[:, 1]), 99.0))
    areas = np.ones(adj.n_brain, dtype=np.float64)
    P_grid, xy_g = build_polar_grid_projector(xy_norm, areas, r_brain=r_brain_n, n_r=8, n_th=12)
    xy_phys_m = np.stack([xy_g[:, 0] * (a_mm * 1e-3), xy_g[:, 1] * (b_mm * 1e-3)], axis=1)
    P_sum = np.where(P_grid > 0, 1.0, 0.0)
    J_g = J_proj @ P_sum.T
    s_col_ref = np.linalg.norm(J_g, axis=0)
    return {
        "xy_phys_m": xy_phys_m,
        "s_col_ref": s_col_ref,
        "tikh_svd": build_weighted_tikh_svd(J_g, p=0.0, s_col_ref=s_col_ref),
    }


def make_smooth_dipole_axis_real(M_real: int) -> np.ndarray:
    M = M_real // 2
    ph = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
    u_c = 0.85 + 0.35 * np.cos(ph) + 0.25 * np.sin(ph)
    u_r = np.concatenate([u_c * np.cos(0.45), u_c * np.sin(0.45)])
    return u_r / max(float(np.linalg.norm(u_r)), 1e-15)
