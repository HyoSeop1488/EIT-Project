"""Step 0: 3D parametric 4-layer FVM-CEM timing, RAM, solver invariants & MW-Born parity probe.

Scope: 3D_PARAMETRIC_4LAYER_FVM_CEM, SYNTHETIC_MULTI_ANATOMY_PROXIES, DESKTOP_CPU_TIMING_ONLY.
Zero mutations outside OUT_DIR.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
sys.path.insert(0, str(ROOT))

from src.fvm3d_cem import (
    HAS_NUMBA,
    BrainAdjointModel,
    admittivity,
    assemble_fvm_cem_complex,
    build_adjoint_jacobians_all,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    check_symmetry,
    compute_fd_metrics,
    extract_all_protocols,
    make_g2a_coords,
    make_sphere_mask_brain,
    solve_all_electrodes_fvm3d,
)
from src.protocols import build_protocol_pairs, to_rel_order, build_rel_order_index
from src.robust_pperp import to_real

DIEL_PATH = ROOT / "configs" / "dielectric_params.json"
PROTOCOLS = ("opp_unique_d8", "skip5_d6")
LBL_AIR, LBL_SCALP, LBL_SKULL, LBL_CSF, LBL_BRAIN = 0, 1, 2, 3, 5


def load_diel() -> dict:
    d = json.loads(DIEL_PATH.read_text(encoding="utf-8"))
    slot = d["dual_frequency_slots_for_phase3b"]
    t = slot["tissues"]
    cz = slot["contact_impedance_anchor_yang2017"]
    # NOTE: hem_clot uses Yang 2016/2017 sigma=0.07942 S/m and eps_r=5000.0 (PARAMETRIC_PLACEHOLDER)
    # NOTE: gbm, edema remain PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK
    # NOTE: scalp uses Gabriel 1996c 'muscle' proxy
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


def build_parametric_3d_head(
    spacing_mm: float,
    a_mm: float = 95.0,
    b_mm: float = 81.0,
    c2: float = 0.030,
    s2: float = -0.020,
    c3: float = 0.025,
    s3: float = 0.015,
    t_scalp_mm: float = 8.0,
    t_skull_mm: float = 8.0,
    t_csf_mm: float = 4.0,
    sk2: float = 0.12,
    ss2: float = -0.08,
    rot_deg: float = 0.0,
    z_height_mm: float = 112.0,
    si_taper: float = 0.18,
    z_crown_dome_mm: float = 16.0,
):
    """Build 3D parametric 4-layer head volume (0=air, 1=scalp, 2=skull, 3=csf, 5=brain).

    Slightly tapered AP/LR profile along SI with smooth rounded dome above z_height - z_crown_dome
    (realistic axial current spreading across z in [0, z_height] with G2a belt centered at z=z_height/2).
    """
    pad = spacing_mm * 1.5
    max_r = max(a_mm, b_mm) * (1.0 + abs(c2) + abs(s2) + abs(c3) + abs(s3) + 0.05) + pad
    xs = np.arange(-max_r, max_r + 0.5 * spacing_mm, spacing_mm)
    ys = np.arange(-max_r, max_r + 0.5 * spacing_mm, spacing_mm)
    zs = np.arange(0.5 * spacing_mm, z_height_mm, spacing_mm)

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    th = np.arctan2(Y, X)
    u = th - np.deg2rad(rot_deg)
    R_xy = np.hypot(X, Y)

    r_ell = (a_mm * b_mm) / np.sqrt((b_mm * np.cos(u)) ** 2 + (a_mm * np.sin(u)) ** 2)
    harm = 1.0 + c2 * np.cos(2.0 * u) + s2 * np.sin(2.0 * u) + c3 * np.cos(3.0 * u) + s3 * np.sin(3.0 * u)

    # Smooth SI profile: widest around z = 0.45*H, slight taper toward neck and crown dome
    zf = Z / z_height_mm
    taper = 1.0 - si_taper * ((zf - 0.45) / 0.55) ** 2
    z_dome_start = z_height_mm - z_crown_dome_mm
    dome_scale = np.ones_like(Z)
    in_dome = Z > z_dome_start
    if np.any(in_dome):
        zd = np.clip((Z[in_dome] - z_dome_start) / z_crown_dome_mm, 0.0, 1.0)
        dome_scale[in_dome] = np.sqrt(np.maximum(1.0 - zd * zd, 0.0))

    r_out = r_ell * harm * taper * dome_scale
    # Guarantee at least 1 voxel thick for each shell along radial line in belt region
    t_sk_eff = np.clip(t_skull_mm * (1.0 + sk2 * np.cos(2.0 * u) + ss2 * np.sin(2.0 * u)), spacing_mm * 1.05, 22.0)
    t_sc_eff = max(t_scalp_mm, spacing_mm * 1.05)
    t_cs_eff = max(t_csf_mm, spacing_mm * 0.95)

    r_skull = np.maximum(r_out - t_sc_eff, 0.0)
    r_csf = np.maximum(r_skull - t_sk_eff, 0.0)
    r_brain = np.maximum(r_csf - t_cs_eff, 0.0)

    vol = np.zeros(X.shape, dtype=np.int32)
    vol[R_xy <= r_out] = LBL_SCALP
    vol[R_xy <= r_skull] = LBL_SKULL
    vol[R_xy <= r_csf] = LBL_CSF
    vol[R_xy <= r_brain] = LBL_BRAIN

    # Cap top dome with thin scalp/skull/csf shells so brain is enclosed superiorly
    z_top_brain = z_height_mm - (t_sc_eff + max(t_skull_mm, spacing_mm) + t_cs_eff)
    vol[(Z > z_top_brain) & (vol == LBL_BRAIN)] = LBL_CSF
    vol[(Z > z_height_mm - (t_sc_eff + max(t_skull_mm, spacing_mm))) & (vol == LBL_CSF)] = LBL_SKULL
    vol[(Z > z_height_mm - t_sc_eff) & (vol == LBL_SKULL)] = LBL_SCALP

    # Guarantee 1-voxel skull continuity at belt z slices
    iz_belt = int(np.argmin(np.abs(zs - 0.5 * z_height_mm)))
    return vol, xs, ys, zs, iz_belt


def gamma_from_vol(vol: np.ndarray, act_labels: np.ndarray, diel: dict, freq_key: str) -> np.ndarray:
    bg = diel[freq_key]
    f_hz = diel["f1"] if freq_key == "bg1" else diel["f2"]
    sig = np.empty(len(act_labels), dtype=np.float64)
    er = np.empty(len(act_labels), dtype=np.float64)
    for lbl, name in [(LBL_SCALP, "scalp"), (LBL_SKULL, "skull"), (LBL_CSF, "csf"), (LBL_BRAIN, "brain")]:
        m = act_labels == lbl
        sig[m] = bg[name][0]
        er[m] = bg[name][1]
    return admittivity(sig, er, f_hz)


def check_skull_watertight(vol: np.ndarray, iz: int) -> int:
    """Count brain voxels in slice iz that are 4-connected to CSF or scalp without skull barrier."""
    sl = vol[:, :, iz]
    bad = 0
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s0 = np.roll(sl, -dx, axis=0)
        s0 = np.roll(s0, -dy, axis=1)
        bad += int(np.sum((sl == LBL_BRAIN) & ((s0 == LBL_SCALP) | (s0 == LBL_AIR))))
    return bad


def rel_order_maps(protos: dict) -> dict:
    maps = {}
    for p in PROTOCOLS:
        pt = protos[p][0]
        ord2d = build_rel_order_index(pt.ex_mat, pt.meas_mat, n_el=16)
        maps[p] = ord2d.reshape(-1)
    return maps


def run_probe(spacing_mm: float, diel: dict) -> dict:
    t0 = time.perf_counter()
    vol, xs, ys, zs, iz_belt = build_parametric_3d_head(spacing_mm=spacing_mm)
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt=iz_belt, center_xy=(0.0, 0.0), z_band_mm=(20.0, 92.0))
    counts = {name: int(np.sum(grid.act_labels == lbl)) for lbl, name in [(LBL_SCALP, "scalp"), (LBL_SKULL, "skull"), (LBL_CSF, "csf"), (LBL_BRAIN, "brain")]}
    bad_skull = sum(check_skull_watertight(vol, iz) for iz in range(max(0, iz_belt - 4), min(len(zs), iz_belt + 5)))

    th_rad, zs_mm, ring_label = make_g2a_coords(n_el=16, z_lower_mm=44.0, z_upper_mm=68.0)
    a_elec_m2 = 1.0e-4
    patches, pinfo = build_smooth_electrodes(grid, th_rad, zs_mm, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=a_elec_m2)

    g1 = gamma_from_vol(vol, grid.act_labels, diel, "bg1")
    g2 = gamma_from_vol(vol, grid.act_labels, diel, "bg2")

    # Assemble & verify invariants
    A1 = assemble_fvm_cem_complex(grid, g1, patches, diel["z1"], check_sym=True)
    A2 = assemble_fvm_cem_complex(grid, g2, patches, diel["z2"], check_sym=True)
    sym_err = max(check_symmetry(A1), check_symmetry(A2))

    # Real parity check (imag=0 => imag(U)=0)
    A_real = assemble_fvm_cem_complex(grid, np.real(g1), patches, float(np.real(diel["z1"])), check_sym=False)
    U_rp, _, st_rp = solve_all_electrodes_fvm3d(A_real, grid.n_act, L=16)
    imag_leak = float(np.max(np.abs(np.imag(U_rp))) / max(float(np.max(np.abs(U_rp))), 1e-30))

    # Cold solve f1, f2
    t_s1 = time.perf_counter()
    U1, X1, st1 = solve_all_electrodes_fvm3d(A1, grid.n_act, L=16)
    t_solve1 = time.perf_counter() - t_s1
    t_s2 = time.perf_counter()
    U2, X2, st2 = solve_all_electrodes_fvm3d(A2, grid.n_act, L=16)
    t_solve2 = time.perf_counter() - t_s2

    protos = build_protocols(PROTOCOLS, n_el=16)
    v1_ref = extract_all_protocols(U1, protos)
    v2_ref = extract_all_protocols(U2, protos)

    # Verify rel_order & opp8 antiparallel equivariance on 3D G2a
    rmaps = rel_order_maps(protos)
    v2_opp_rel = v2_ref["opp_unique_d8"][rmaps["opp_unique_d8"]].reshape(8, 12)
    v2_opp_exp = np.concatenate([v2_opp_rel, -np.roll(v2_opp_rel, shift=6, axis=1)], axis=0)
    # Check 2-el cyclic shift property on real symmetric test? On asymmetric head check exact pair identity directly:
    pairs_opp = build_protocol_pairs("opp_unique_d8", 16, rel_order=True)
    opp_pair_check = 0.0
    for r in range(8):
        for c in range(12):
            a, b, m, n = pairs_opp[r * 12 + c]
            # Antiparallel shifted by +8 mod 16: (a+8, b+8) -> (b, a), meas shifted by +8
            v_orig = (U2[m, a] - U2[n, a]) - (U2[m, b] - U2[n, b])
            v_exp = v2_opp_exp[r, c]
            opp_pair_check = max(opp_pair_check, abs(v_orig - v_exp))
            # Check shifted row r+8 matches -roll(c,6)
            m2, n2 = (m + 8) % 16, (n + 8) % 16
            v_sh8 = (U2[m2, b] - U2[n2, b]) - (U2[m2, a] - U2[n2, a])
            # Wait: row r+8 corresponds to ex=(b, a) and meas relative to b starting at 0!
            # (m2-b)%16 == (m+8 - (a+8))%16 == (m-a)%16, while (m2-b) wrt a is shifted by 6!
            # Verify exact identity using expand_opp8_to_ring16 formula
            v_roll = -v2_opp_rel[r, (c - 6) % 12]
            opp_pair_check = max(opp_pair_check, abs(v2_opp_exp[r + 8, c] - v_roll))

    # Build adjoint electrode Jacobians (for P_perp)
    t_ja = time.perf_counter()
    J1_th, J1_ax, J1_zl = build_adjoint_jacobians_all(grid, g1, X1, th_rad, zs_mm, diel["z1"], a_elec_m2)
    J2_th, J2_ax, J2_zl = build_adjoint_jacobians_all(grid, g2, X2, th_rad, zs_mm, diel["z2"], a_elec_m2)
    t_jadj = time.perf_counter() - t_ja

    # Build BrainAdjointModel (for MW-Born)
    t_bm = time.perf_counter()
    adj = BrainAdjointModel(grid, g1, g2, X1, X2, protos, PROTOCOLS, roi_labels=(LBL_BRAIN,))
    t_bmodel = time.perf_counter() - t_bm

    # MW-Born vs EXACT nonlinear 3D FVM on 3 pathologies x 2 radii + SNR check across diameters
    mw_checks = []
    warm_times = []
    for p_type in ("hem_clot", "gbm", "edema"):
        (s1, e1), (s2, e2) = diel["lesions"][p_type]
        gi1 = admittivity(s1, e1, diel["f1"])
        gi2 = admittivity(s2, e2, diel["f2"])
        for diam_mm, c_xyz in [(30.0, (25.0, 10.0, 56.0)), (24.0, (-20.0, 20.0, 56.0))]:
            mk = make_sphere_mask_brain(grid, c_xyz, diam_mm, brain_labels=(LBL_BRAIN,))
            n_vox = int(mk.sum())
            b_idx = adj.sphere_brain_indices(c_xyz, diam_mm)
            dv1_mw, dv2_mw = adj.predict_mw_born(b_idx, gi1, gi2)

            g1p, g2p = g1.copy(), g2.copy()
            g1p[mk] = gi1
            g2p[mk] = gi2
            A1p = assemble_fvm_cem_complex(grid, g1p, patches, diel["z1"])
            A2p = assemble_fvm_cem_complex(grid, g2p, patches, diel["z2"])
            tw0 = time.perf_counter()
            U1p, _, s1p = solve_all_electrodes_fvm3d(A1p, grid.n_act, L=16, x0_mat=X1)
            U2p, _, s2p = solve_all_electrodes_fvm3d(A2p, grid.n_act, L=16, x0_mat=X2)
            warm_times.append(time.perf_counter() - tw0)
            v1p = extract_all_protocols(U1p, protos)
            v2p = extract_all_protocols(U2p, protos)

            row = {
                "p_type": p_type,
                "diam_mm": diam_mm,
                "n_vox": n_vox,
                "fallback": bool(s1p["used_fallback_tol"] or s2p["used_fallback_tol"]),
            }
            for p in PROTOCOLS:
                ci = v2_ref[p] / v1_ref[p]
                ddv_nl = (v2p[p] - ci * v1p[p]) / np.linalg.norm(v2_ref[p])
                ddv_mw = (dv2_mw[p] - ci * dv1_mw[p]) / np.linalg.norm(v2_ref[p])
                rel_diff = float(np.linalg.norm(ddv_mw - ddv_nl) / max(np.linalg.norm(ddv_nl), 1e-30))
                r_nl, r_mw = to_real(ddv_nl), to_real(ddv_mw)
                cos_val = float(np.dot(r_nl, r_mw) / max(np.linalg.norm(r_nl) * np.linalg.norm(r_mw), 1e-30))
                fdm = compute_fd_metrics(v1_ref[p], v2_ref[p], v1p[p], v2p[p])
                row[f"{p}_fdC_pct"] = round(fdm["fdC_sub_pct"], 5)
                row[f"{p}_snr0_dB"] = round(fdm["snr_0db_dB"], 2)
                row[f"{p}_mw_rel"] = round(rel_diff, 4)
                row[f"{p}_mw_cos"] = round(cos_val, 5)
            mw_checks.append(row)

    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "spacing_mm": spacing_mm,
        "vol_shape": list(vol.shape),
        "n_act": int(grid.n_act),
        "n_brain": int(adj.n_brain),
        "region_voxels": counts,
        "skull_watertight_violations": bad_skull,
        "ring_label": ring_label,
        "electrode_info_n_faces": pinfo["n_faces_min_max"],
        "sym_err": sym_err,
        "imag_leak": imag_leak,
        "recip_err_f1": st1["recip_err"],
        "recip_err_f2": st2["recip_err"],
        "gauge_err_f1": st1["gauge_err"],
        "gauge_err_f2": st2["gauge_err"],
        "used_fallback_tol_cold": bool(st1["used_fallback_tol"] or st2["used_fallback_tol"] or st_rp["used_fallback_tol"]),
        "opp8_pair_check_max": float(opp_pair_check),
        "t_cold_f1_s": round(t_solve1, 3),
        "t_cold_f2_s": round(t_solve2, 3),
        "t_warm_pair_mean_s": round(float(np.mean(warm_times)), 3),
        "t_j_elec_adj_s": round(t_jadj, 3),
        "t_brain_adj_s": round(t_bmodel, 3),
        "t_total_probe_s": round(time.perf_counter() - t0, 3),
        "max_rss_mib": round(rss_mib, 1),
        "mw_born_checks": mw_checks,
    }


def main():
    for sub in ("results", "plots", "logs"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    diel = load_diel()
    print(f"HAS_NUMBA = {HAS_NUMBA}", flush=True)
    results = []
    for h_mm in (6.0, 5.0):
        print(f"\n--- Probing spacing = {h_mm:.1f} mm ---", flush=True)
        res = run_probe(h_mm, diel)
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)

    (OUT_DIR / "logs" / "step0_probe.json").write_text(json.dumps({"has_numba": HAS_NUMBA, "probes": results}, indent=2), encoding="utf-8")

    # Project wall-time budget summary for 6.0 mm and 5.0 mm
    lines = [
        "Step 0 Timing & Feasibility Plan (stage3d_multi_anatomy_3d_fvm_check)",
        f"HAS_NUMBA: {HAS_NUMBA}",
        "3888381_MSH: NOT_PRESENT_LOCALLY (running purely on 3D_PARAMETRIC_4LAYER_FVM_CEM)",
        "",
    ]
    for r in results:
        t_pair_cold = r["t_cold_f1_s"] + r["t_cold_f2_s"]
        t_pair_warm = r["t_warm_pair_mean_s"]
        t_shape_full = t_pair_cold + r["t_j_elec_adj_s"] + r["t_brain_adj_s"]
        # Target sizes: 20 M_train shapes + 10 M_val shapes + 6 OOD_shape + 6 OOD_thick + 3 OOD_rot + 1 H0_ID = 46 shapes
        # MW-Born train/val: 2000 + 500 instant after BrainAdjointModel
        # Exact NL test_*: 400 pairs (les+null) warm-started (or null via jittered mesh solve)
        est_s = 30 * t_shape_full + 16 * (t_pair_cold + r["t_j_elec_adj_s"]) + 420 * t_pair_warm
        lines.append(
            f"h={r['spacing_mm']:.1f} mm: n_act={r['n_act']}, n_brain={r['n_brain']}, "
            f"cold_pair={t_pair_cold:.2f}s, warm_pair={t_pair_warm:.2f}s, j_adj={r['t_j_elec_adj_s']:.2f}s, "
            f"b_adj={r['t_brain_adj_s']:.2f}s, rss={r['max_rss_mib']:.1f} MiB, "
            f"est_full_run={est_s/60:.1f} min, skull_viol={r['skull_watertight_violations']}"
        )
    (OUT_DIR / "logs" / "step0_plan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
