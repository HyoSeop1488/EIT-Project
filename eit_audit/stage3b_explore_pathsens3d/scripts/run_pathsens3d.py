#!/usr/bin/env python3
"""Stage 3B-Explore-PathSens3D: Exact 6-compartment 3D FVM-CEM (complex128)
sensitivity sweep across 15 pathology dielectric brackets on G2a & G2b opp_unique_d8.

Reuses read-only:
  - eit_audit/stage3b_explore_fdeit3d/scripts/fvm3d_complex.py
  - eit_audit/stage3b_explore_comp3d/scripts/comp3d_common.py
  - eit_audit/stage3b_explore_comp3d/results/expA_signal_decomp.csv
  - eit_audit/stage3b_explore_comp3d/results/expC_lesion_retention.csv
  - eit_audit/stage3b_explore_comp3d/results/expC_nuisance_projection.csv
  - configs/dielectric_params.json
  - eit_audit/stage3b_explore_lit_pathology/results/pathology_lit_verification.json

No edits to src/, configs/, notebooks/, docs, or prior stage directories.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
LOG_DIR = OUT_DIR / "logs"
REPO_DIR = Path("/content/EIT-Project")
COMP3D_RES = REPO_DIR / "eit_audit" / "stage3b_explore_comp3d" / "results"
CACHE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
MSH_PATH = CACHE_DIR / "realistic_tet_mesh_6c.msh"
EXPECTED_MD5 = "247d5f512295fb4fd8fe66031ba059fc"

PRIOR_COMP3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_comp3d" / "scripts"
PRIOR_FDEIT3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "scripts"
for _p in (str(SCRIPT_DIR), str(REPO_DIR), str(PRIOR_COMP3D_SCRIPTS), str(PRIOR_FDEIT3D_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cases_loader as cl  # noqa: E402
import comp3d_common as cc  # noqa: E402
from fvm3d_complex import (  # noqa: E402
    PRIOR_STEP2_JSON,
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
from src.features import calibrate_ci_complex  # noqa: E402

SEED = 42
TARGET_GEOMS = ("G2a", "G2b")
TARGET_PROT = "opp_unique_d8"
OMEGA = 1.55
RTOL_PRIMARY = 1e-10
RTOL_FALLBACK = 1e-9

# Physical scaling weights matching step3_expC_projection.py verbatim
SIG_THETA = np.deg2rad(0.25)
SIG_AXIAL = 0.5
SIG_ZL_REL = 0.05

NUISANCE_CONDS = ("nl_tang_0.25", "nl_axial_0.5", "unif_0.5x_sweat", "D2_spongiosa_mm")


def to_real(v: np.ndarray) -> np.ndarray:
    return np.concatenate([np.real(v), np.imag(v)], axis=0)


def mat_to_real(J_cols: np.ndarray) -> np.ndarray:
    return np.vstack([np.real(J_cols), np.imag(J_cols)])


def make_ortho_basis_real(M_real: np.ndarray, rank: int | None = None) -> np.ndarray:
    U, s, _ = np.linalg.svd(M_real, full_matrices=False)
    if rank is not None:
        return U[:, :min(int(rank), U.shape[1])]
    r = int(np.sum(s > 1e-10 * max(float(s[0]), 1e-30)))
    return U[:, :r]


def proj_perp_norm_real(Q: np.ndarray, v_cplx: np.ndarray) -> float:
    y = to_real(v_cplx)
    if Q.shape[1] == 0:
        return float(np.linalg.norm(y))
    return float(np.linalg.norm(y - Q @ (Q.T @ y)))


def solve_with_tol_assert(A, n_act, x0_mat, label: str):
    U, X, st = solve_ssor_cocg_fast(A, n_act, 16, omega=OMEGA, x0_mat=x0_mat, rtol=RTOL_PRIMARY, maxiter=2500)
    used_fallback = False
    if st["max_rel_res"] > RTOL_PRIMARY * 1.05:
        if st["max_rel_res"] <= RTOL_FALLBACK:
            used_fallback = True
            print(f"  [WARN fallback tol] {label}: rel_res={st['max_rel_res']:.2e}", flush=True)
        else:
            raise AssertionError(f"Solve residual too high for {label}: {st['max_rel_res']:.2e}")
    return U, X, st, used_fallback


def ensure_vox4mm_cache():
    c4_path = CACHE_DIR / "_cache_vox4mm.npz"
    if c4_path.exists():
        d4 = np.load(c4_path)
        return d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), 0.0, True
    t0 = time.perf_counter()
    assert MSH_PATH.exists(), f"Missing mesh file: {MSH_PATH}"
    _, _, _, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(str(MSH_PATH))
    vol, xs, ys, zs, iz_belt = voxelize_msh(nodes_xyz, tet_nodes, tet_phys_tag, spacing_mm=4.0)
    np.savez_compressed(c4_path, vol=vol, xs=xs, ys=ys, zs=zs, iz_belt=np.int32(iz_belt))
    del nodes_xyz, tet_nodes, tet_phys_tag
    return vol, xs, ys, zs, int(iz_belt), time.perf_counter() - t0, False


def build_pperp_projectors(grid, diel, b: Dict, th0: np.ndarray, zs0: np.ndarray, protos: Dict):
    """Build exact real-stacked J_pos_plus_zprop (r=48) projectors for TARGET_PROT."""
    p = TARGET_PROT
    v1_b = extract_all_protocols(b["U1"], {p: protos[p]})[p]
    v2_b = extract_all_protocols(b["U2"], {p: protos[p]})[p]
    c_b = v2_b / v1_b

    J1_th, J1_ax, J1_zl = cc.build_adjoint_jacobians_all(grid, b["gam1"], b["X1"], th0, zs0, b["z1"], diel["a_elec_m2"])
    J2_th, J2_ax, J2_zl = cc.build_adjoint_jacobians_all(grid, b["gam2"], b["X2"], th0, zs0, b["z2"], diel["a_elec_m2"])

    Jv1_th = np.column_stack([extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)])
    Jv2_th = np.column_stack([extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)])
    Jv1_ax = np.column_stack([extract_all_protocols(J1_ax[l], {p: protos[p]})[p] for l in range(16)])
    Jv2_ax = np.column_stack([extract_all_protocols(J2_ax[l], {p: protos[p]})[p] for l in range(16)])
    Jv1_zr = np.column_stack([extract_all_protocols(J1_zl[l], {p: protos[p]})[p] * b["z1"] for l in range(16)])
    Jv2_zr = np.column_stack([extract_all_protocols(J2_zl[l], {p: protos[p]})[p] * b["z2"] for l in range(16)])

    cb = c_b[:, None]
    F_all_prop_r = np.hstack([
        mat_to_real((Jv2_th - cb * Jv1_th) * SIG_THETA),
        mat_to_real((Jv2_ax - cb * Jv1_ax) * SIG_AXIAL),
        mat_to_real((Jv2_zr - cb * Jv1_zr) * SIG_ZL_REL),
    ])
    T_all_r = np.hstack([
        mat_to_real(Jv2_th * SIG_THETA),
        mat_to_real(Jv2_ax * SIG_AXIAL),
        mat_to_real(Jv2_zr * SIG_ZL_REL),
    ])
    Q_fdC = make_ortho_basis_real(F_all_prop_r)
    Q_td100 = make_ortho_basis_real(T_all_r)
    assert Q_fdC.shape[1] == 48, f"Expected rank 48 for Q_fdC, got {Q_fdC.shape[1]}"
    assert Q_td100.shape[1] == 48, f"Expected rank 48 for Q_td100, got {Q_td100.shape[1]}"
    return Q_fdC, Q_td100, v1_b, v2_b


def load_nuisance_artifacts() -> Dict[Tuple[str, str, str], Dict[str, float]]:
    dfp = pd.read_csv(COMP3D_RES / "expC_nuisance_projection.csv")
    out: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for gn in TARGET_GEOMS:
        for proj_mode in ("none", "J_pos_plus_zprop"):
            for cond in NUISANCE_CONDS:
                sub = dfp[
                    (dfp["geometry"] == gn)
                    & (dfp["protocol"] == TARGET_PROT)
                    & (dfp["proj_mode"] == proj_mode)
                    & (dfp["condition"] == cond)
                ]
                assert len(sub) == 1, f"Expected 1 row for {(gn, proj_mode, cond)}, got {len(sub)}"
                r = sub.iloc[0]
                if proj_mode == "J_pos_plus_zprop":
                    assert int(r["rank_fdC"]) == 48, f"Rank mismatch for {gn}: {r['rank_fdC']}"
                out[(gn, proj_mode, cond)] = {
                    "proj_fdC_pct": float(r["proj_fdC_pct"]),
                    "raw_fdC_pct": float(r["raw_fdC_pct"]),
                    "proj_td100_pct": float(r["proj_td100_pct"]),
                    "raw_td100_pct": float(r["raw_td100_pct"]),
                }
    return out


def verify_parity(df_res: pd.DataFrame) -> Dict:
    dfa = pd.read_csv(COMP3D_RES / "expA_signal_decomp.csv")
    dfl = pd.read_csv(COMP3D_RES / "expC_lesion_retention.csv")

    checks = []

    def _chk(label, got, ref, tol_rel=0.005):
        rel = abs(got - ref) / max(abs(ref), 1e-15)
        ok = rel <= tol_rel
        checks.append({"check": label, "got": float(got), "ref": float(ref), "rel_diff_pct": float(100.0 * rel), "pass": bool(ok)})
        status = "PASS" if ok else "FAIL"
        print(f"  [PARITY {status}] {label:48s}: got={got:.6f} ref={ref:.6f} (rel={100.0*rel:.5f}%)", flush=True)
        if not ok:
            raise AssertionError(f"Parity gate FAILED for {label}: got={got} vs ref={ref} (rel={100*rel:.4f}%)")

    map_anchor = {
        "hem_clot_cur_5000": "hemorrhage_clotted",
        "gbm_cur_disp_p25_er15": "glioblastoma_disp",
        "edema_cur_140hz_anchor": "vasogenic_edema",
    }

    print("\n=== STEP 1.2: EXACT PARITY GATE VS comp3d ===", flush=True)
    for gn, cid, diam, loc, field_got, field_ref, tbl in [
        ("G2a", "hem_clot_cur_5000", 30, "center", "fdC_sub_pct", "fdC_sub_pct", dfa),
        ("G2a", "hem_clot_cur_5000", 30, "center", "snr0_dB", "snr_0db_dB", dfa),
        ("G2a", "hem_clot_cur_5000", 30, "center", "phase_deg", "phase_deg", dfa),
        ("G2a", "gbm_cur_disp_p25_er15", 30, "center", "fdC_sub_pct", "fdC_sub_pct", dfa),
        ("G2a", "gbm_cur_disp_p25_er15", 30, "center", "snr0_dB", "snr_0db_dB", dfa),
        ("G2a", "edema_cur_140hz_anchor", 30, "center", "fdC_sub_pct", "fdC_sub_pct", dfa),
        ("G2a", "edema_cur_140hz_anchor", 30, "center", "snr0_dB", "snr_0db_dB", dfa),
        ("G2a", "edema_cur_140hz_anchor", 20, "left_Y+", "ret_fdC_pct", "ret_fdC_pct", dfl),
        ("G2b", "hem_clot_cur_5000", 30, "center", "fdC_sub_pct", "fdC_sub_pct", dfa),
        ("G2b", "hem_clot_cur_5000", 30, "center", "snr0_dB", "snr_0db_dB", dfa),
        ("G2b", "gbm_cur_disp_p25_er15", 30, "center", "fdC_sub_pct", "fdC_sub_pct", dfa),
        ("G2b", "gbm_cur_disp_p25_er15", 30, "center", "snr0_dB", "snr_0db_dB", dfa),
        ("G2b", "edema_cur_140hz_anchor", 30, "front", "ret_fdC_pct", "ret_fdC_pct", dfl),
    ]:
        r_got = df_res[
            (df_res["geometry"] == gn) & (df_res["case_id"] == cid)
            & (df_res["diam_mm"] == diam) & (df_res["location"] == loc)
        ].iloc[0]
        if tbl is dfa:
            r_ref = dfa[
                (dfa["geometry"] == gn) & (dfa["protocol"] == TARGET_PROT)
                & (dfa["pathology"] == map_anchor[cid])
                & (dfa["diam_mm"] == diam) & (dfa["location"] == loc)
            ].iloc[0]
        else:
            r_ref = dfl[
                (dfl["geometry"] == gn) & (dfl["protocol"] == TARGET_PROT)
                & (dfl["proj_mode"] == "J_pos_plus_zprop")
                & (dfl["pathology"] == map_anchor[cid])
                & (dfl["diam_mm"] == diam) & (dfl["location"] == loc)
            ].iloc[0]
        _chk(f"{gn} {diam}{loc} {cid} {field_got}", r_got[field_got], r_ref[field_ref], tol_rel=0.005)

    # Also verify ADC DR parity from expA
    for gn in TARGET_GEOMS:
        got_dr = float(df_res[df_res["geometry"] == gn]["adc_dr_100k_dB"].iloc[0])
        ref_dr = float(dfa[(dfa["geometry"] == gn) & (dfa["protocol"] == TARGET_PROT)]["adc_dr_100k_dB"].iloc[0])
        _chk(f"{gn} adc_dr_100k_dB", got_dr, ref_dr, tol_rel=0.005)

    return {"all_pass": all(c["pass"] for c in checks), "max_rel_diff_pct": max(c["rel_diff_pct"] for c in checks), "checks": checks}


def main():
    t_start = time.perf_counter()
    np.random.seed(SEED)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Step 0.4: resolve and write 15 cases
    cases, meta = cl.load_all_15_cases()
    cases_txt = cl.format_cases_table(cases, meta)
    (LOG_DIR / "step0_cases.txt").write_text(cases_txt)
    print(cases_txt, flush=True)

    # Verify nuisance projection CSV keys up front
    nuis = load_nuisance_artifacts()
    print(f"Loaded {len(nuis)} verified nuisance entries from comp3d expC_nuisance_projection.csv", flush=True)

    # Voxelization (4.0 mm)
    vol, xs, ys, zs, iz_belt, t_vox, used_cache = ensure_vox4mm_cache()
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    locs2 = s2["inclusion_placements"]
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy)
    print(f"Grid ready: n_act={grid.n_act:,}, spacing={grid.spacing_mm:.1f} mm, vox_cached={used_cache}, t_vox={t_vox:.1f}s, RSS={get_rss_mb():.0f} MB", flush=True)
    assert grid.n_act == 60222, f"Unexpected active voxel count: {grid.n_act}"

    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]
    gam_d1_1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam_d1_2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)
    protos = build_protocols((TARGET_PROT,))

    # Build electrode patches for G2a & G2b
    patches_by_geom = {}
    coords_by_geom = {}
    for gn in TARGET_GEOMS:
        th, zsg, desc = cc.make_geom_coords(gn)
        patches, _ = build_smooth_electrodes(grid, th, zsg, 5.0, 5.0, diel["a_elec_m2"])
        patches_by_geom[gn] = patches
        coords_by_geom[gn] = (th, zsg, desc)

    # Precompute lesion masks (shared across G2a & G2b!)
    def _cxyz(diam: int, loc: str) -> List[float]:
        return locs2["20mm"][loc]["center_mm"] + [56.0]

    # Core grid: 15 cases x (30mm center, 30mm front) + 4 edema/ischemic x (20mm left_Y+) = 34 configs
    configs: List[Tuple[cl.PathologyCase, int, str]] = []
    for c in cases:
        configs.append((c, 30, "center"))
        configs.append((c, 30, "front"))
    for c in cases:
        if c.group == "edema_ischemic":
            configs.append((c, 20, "left_Y+"))
    assert len(configs) == 34, f"Expected 34 configs, got {len(configs)}"

    masks = {}
    for diam, loc in {(d, l) for _, d, l in configs}:
        m = make_sphere_mask_brain(grid, _cxyz(diam, loc), float(diam))
        masks[(diam, loc)] = m
        v_act = float(m.sum()) * (grid.spacing_mm ** 3)
        v_nom = (4.0 / 3.0) * np.pi * ((0.5 * diam) ** 3)
        print(f"  Mask {diam}mm {loc:7s}: center={_cxyz(diam, loc)} n_vox={int(m.sum())} vol={v_act:.0f}/{v_nom:.0f} mm3 ({v_act/v_nom:.4f})", flush=True)

    # Step 0.5: Timing probe (JIT warmup + 1 cold healthy solve + 1 warm-started 30mm lesion solve on G2a 100kHz)
    print("\n=== STEP 0.5: TIMING PROBE (G2a, 100 kHz) ===", flush=True)
    cc.warmup_solver(grid, gam_d1_2, patches_by_geom["G2a"], diel["z_yang_100k"])
    t_p0 = time.perf_counter()
    A_g2a_2 = assemble_fvm_cem_complex(grid, gam_d1_2, patches_by_geom["G2a"], diel["z_yang_100k"])
    U_g2a_2, X_g2a_2, st_cold, fb_cold = solve_with_tol_assert(A_g2a_2, grid.n_act, None, "probe_G2a_cold_f2")
    dt_cold = time.perf_counter() - t_p0

    t_p1 = time.perf_counter()
    g_test = gam_d1_2.copy()
    g_test[masks[(30, "center")]] = admittivity(cases[0].sigma_f2, cases[0].eps_r_f2, f2, eps0)
    A_test = assemble_fvm_cem_complex(grid, g_test, patches_by_geom["G2a"], diel["z_yang_100k"])
    _, _, st_warm, fb_warm = solve_with_tol_assert(A_test, grid.n_act, X_g2a_2, "probe_G2a_warm_30ctr_f2")
    dt_warm = time.perf_counter() - t_p1

    n_total_lesion_solves = len(configs) * len(TARGET_GEOMS) * 2
    est_wall_s = 3 * dt_cold + n_total_lesion_solves * dt_warm + 10.0
    print(f"  Cold healthy 100kHz (16 basis): {dt_cold:.2f}s (it={st_cold['max_iters']}, res={st_cold['max_rel_res']:.2e}, sym={st_cold['recip_err']:.2e})", flush=True)
    print(f"  Warm 30mm lesion 100kHz (16 basis): {dt_warm:.2f}s (it={st_warm['max_iters']}, res={st_warm['max_rel_res']:.2e})", flush=True)
    print(f"  Projected wall time (34 configs x 2 geoms x 2 freqs = {n_total_lesion_solves} warm solves): {est_wall_s:.1f}s ({est_wall_s/60.0:.2f} min)", flush=True)

    if est_wall_s > 720.0:
        print("  [GUARD] Projected > 12 min! Dropping 20mm left_Y+ configs.", flush=True)
        configs = [(c, d, l) for (c, d, l) in configs if not (d == 20 and l == "left_Y+")]
        est_wall_s = 3 * dt_cold + len(configs) * len(TARGET_GEOMS) * 2 * dt_warm + 10.0

    # Step 1.1: Healthy D1 baselines + P_perp projectors
    print("\n=== STEP 1.1: HEALTHY D1 BASELINES & P_perp (J_pos_plus_zprop, r=48) ===", flush=True)
    bases = {}
    proj_by_geom = {}
    baseline_stats = {}
    fallback_count = int(fb_cold) + int(fb_warm)

    for gn in TARGET_GEOMS:
        th, zsg, desc = coords_by_geom[gn]
        pj = patches_by_geom[gn]
        A1 = assemble_fvm_cem_complex(grid, gam_d1_1, pj, diel["z_yang_10k"])
        U1, X1, st1, fb1 = solve_with_tol_assert(A1, grid.n_act, None, f"{gn}_healthy_f1")
        if gn == "G2a":
            U2, X2, st2, fb2 = U_g2a_2, X_g2a_2, st_cold, False
        else:
            A2 = assemble_fvm_cem_complex(grid, gam_d1_2, pj, diel["z_yang_100k"])
            U2, X2, st2, fb2 = solve_with_tol_assert(A2, grid.n_act, None, f"{gn}_healthy_f2")
        fallback_count += int(fb1) + int(fb2)
        b = {"U1": U1, "X1": X1, "U2": U2, "X2": X2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2}
        bases[gn] = b

        t_pj = time.perf_counter()
        Q_fdC, Q_td100, v1_b, v2_b = build_pperp_projectors(grid, diel, b, th, zsg, protos)
        dt_pj = time.perf_counter() - t_pj
        n2_b = float(np.linalg.norm(v2_b))
        min_u2 = float(np.min(np.abs(v2_b)))
        max_u2 = float(np.max(np.abs(v2_b)))
        dr_100k = float(20.0 * np.log10(max_u2 / min_u2))
        dr_10k = float(20.0 * np.log10(np.max(np.abs(v1_b)) / np.min(np.abs(v1_b))))
        proj_by_geom[gn] = (Q_fdC, Q_td100, v1_b, v2_b, n2_b, dr_100k, dr_10k)
        baseline_stats[gn] = {
            "desc": desc, "f1": st1, "f2": st2, "proj_build_s": round(dt_pj, 3),
            "adc_dr_100k_dB": dr_100k, "adc_dr_10k_dB": dr_10k,
            "min_abs_U2": min_u2, "max_abs_U2": max_u2, "norm_v2": n2_b,
        }
        print(f"  {gn} ({desc}): f1={st1['solve_time_s']:.2f}s(res={st1['max_rel_res']:.2e}) | "
              f"f2={st2['solve_time_s']:.2f}s(res={st2['max_rel_res']:.2e}) | "
              f"DR100={dr_100k:.2f} dB | P_perp built in {dt_pj:.2f}s (rank={Q_fdC.shape[1]})", flush=True)

    # Step 1.3: Run all configs across G2a & G2b
    print(f"\n=== STEP 1.3: FULL 3D FVM SWEEP ({len(configs)} configs x 2 geoms = {len(configs)*2} pairs) ===", flush=True)
    rows: List[Dict] = []
    t_sweep = time.perf_counter()
    max_rel_res_all = 0.0
    max_recip_all = 0.0
    max_gauge_all = 0.0

    for gn in TARGET_GEOMS:
        b = bases[gn]
        pj = patches_by_geom[gn]
        Q_fdC, Q_td100, v1_b, v2_b, n2_b, dr_100k, dr_10k = proj_by_geom[gn]
        for idx_c, (c, diam, loc) in enumerate(configs):
            mask = masks[(diam, loc)]
            n_vox = int(mask.sum())
            vol_mm3 = float(n_vox * (grid.spacing_mm ** 3))
            vol_nom = float((4.0 / 3.0) * np.pi * ((0.5 * diam) ** 3))

            g1 = b["gam1"].copy()
            g1[mask] = admittivity(c.sigma_f1, c.eps_r_f1, f1, eps0)
            g2 = b["gam2"].copy()
            g2[mask] = admittivity(c.sigma_f2, c.eps_r_f2, f2, eps0)

            A1 = assemble_fvm_cem_complex(grid, g1, pj, b["z1"])
            U1, _, st1, fb1 = solve_with_tol_assert(A1, grid.n_act, b["X1"], f"{gn}_{diam}{loc}_{c.case_id}_f1")
            A2 = assemble_fvm_cem_complex(grid, g2, pj, b["z2"])
            U2, _, st2, fb2 = solve_with_tol_assert(A2, grid.n_act, b["X2"], f"{gn}_{diam}{loc}_{c.case_id}_f2")
            fallback_count += int(fb1) + int(fb2)
            max_rel_res_all = max(max_rel_res_all, st1["max_rel_res"], st2["max_rel_res"])
            max_recip_all = max(max_recip_all, st1["recip_err"], st2["recip_err"])
            max_gauge_all = max(max_gauge_all, st1["gauge_err"], st2["gauge_err"])

            v1l = extract_all_protocols(U1, {TARGET_PROT: protos[TARGET_PROT]})[TARGET_PROT]
            v2l = extract_all_protocols(U2, {TARGET_PROT: protos[TARGET_PROT]})[TARGET_PROT]

            fdm = compute_fd_metrics(v1_b, v2_b, v1l, v2l)
            cal = calibrate_ci_complex(v1l, v2l, v1_b, v2_b)
            ddv_c = cal["ddv_fd_c"]
            dv2 = v2l - v2_b

            fdC_proj_pct = 100.0 * proj_perp_norm_real(Q_fdC, ddv_c) / n2_b
            td100_proj_pct = 100.0 * proj_perp_norm_real(Q_td100, dv2) / n2_b
            ret_fdC = 100.0 * fdC_proj_pct / max(fdm["fdC_sub_pct"], 1e-15)
            ret_td100 = 100.0 * td100_proj_pct / max(fdm["td_100k_pct"], 1e-15)

            snr0 = float(-20.0 * np.log10(max(fdm["fdC_sub_pct"] / 100.0, 1e-15)))
            snr0p = float(-20.0 * np.log10(max(fdC_proj_pct / 100.0, 1e-15)))

            row = {
                "geometry": gn,
                "protocol": TARGET_PROT,
                "group": c.group,
                "case_id": c.case_id,
                "is_anchor": bool(c.is_anchor),
                "anchor_id": c.anchor_id,
                "source_tag": c.source_tag,
                "diam_mm": int(diam),
                "location": loc,
                "n_vox": n_vox,
                "vol_3d_mm3": vol_mm3,
                "vol_nominal_mm3": vol_nom,
                "vol_ratio": vol_mm3 / vol_nom,
                "sigma_f1": c.sigma_f1,
                "eps_r_f1": c.eps_r_f1,
                "sigma_f2": c.sigma_f2,
                "eps_r_f2": c.eps_r_f2,
                "adc_dr_100k_dB": dr_100k,
                "adc_dr_10k_dB": dr_10k,
                "td_10k_pct": fdm["td_10k_pct"],
                "td_100k_pct": fdm["td_100k_pct"],
                "fdW_sub_pct": fdm["fdW_sub_pct"],
                "fdC_sub_pct": fdm["fdC_sub_pct"],
                "bg_res_c_pct": fdm["bg_res_c_pct"],
                "phase_deg": fdm["phase_deg"],
                "amp_ratio": fdm["amp_ratio"],
                "fdC_proj_pct": fdC_proj_pct,
                "ret_fdC_pct": ret_fdC,
                "td100_proj_pct": td100_proj_pct,
                "ret_td100_pct": ret_td100,
                "snr0_dB": snr0,
                "snr0_p10_dB": snr0 + 10.0,
                "snr0p_dB": snr0p,
                "snr0p_p10_dB": snr0p + 10.0,
                "snr_penalty_pperp_dB": snr0p - snr0,
                "snr0p_K16_0db_dB": snr0p - 10.0 * np.log10(16.0),
                "snr0p_K64_0db_dB": snr0p - 10.0 * np.log10(64.0),
                "snr0p_K256_0db_dB": snr0p - 10.0 * np.log10(256.0),
                "snr0p_K16_p10_dB": snr0p + 10.0 - 10.0 * np.log10(16.0),
                "snr0p_K64_p10_dB": snr0p + 10.0 - 10.0 * np.log10(64.0),
                "snr0p_K256_p10_dB": snr0p + 10.0 - 10.0 * np.log10(256.0),
                "solve_s_f1": st1["solve_time_s"],
                "solve_s_f2": st2["solve_time_s"],
                "iters_max_f1": st1["max_iters"],
                "iters_max_f2": st2["max_iters"],
                "rel_res_max_f1": st1["max_rel_res"],
                "rel_res_max_f2": st2["max_rel_res"],
            }

            # SAR from verified comp3d expC_nuisance_projection.csv
            for cond in NUISANCE_CONDS:
                art_none = nuis[(gn, "none", cond)]
                art_proj = nuis[(gn, "J_pos_plus_zprop", cond)]
                row[f"sar_unproj_{cond}"] = fdm["fdC_sub_pct"] / art_none["raw_fdC_pct"]
                row[f"sar_proj_{cond}"] = fdC_proj_pct / art_proj["proj_fdC_pct"]
                row[f"sar_td100_proj_{cond}"] = td100_proj_pct / art_proj["proj_td100_pct"]

            rows.append(row)
            if (idx_c + 1) % 5 == 0 or idx_c == len(configs) - 1:
                print(
                    f"  [{gn} {idx_c+1:2d}/{len(configs)}] {diam}{loc[:3]} {c.case_id:28s}: "
                    f"fdC={fdm['fdC_sub_pct']:.5f}% (p={fdC_proj_pct:.5f}%, ret={ret_fdC:5.1f}%) "
                    f"SNR0p={snr0p:5.2f} dB ph={fdm['phase_deg']:+7.2f}° | elapsed={time.perf_counter()-t_sweep:.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(rows)

    # Compute delta dB vs corresponding cur anchor (matched geometry, diam_mm, location)
    # Sign convention: +dB = STRONGER signal than anchor (i.e., +20*log10(fdC / fdC_anchor) = snr_anchor - snr)
    anchor_lookup = {}
    for _, r in df[df["is_anchor"]].iterrows():
        anchor_lookup[(r["geometry"], r["case_id"], int(r["diam_mm"]), r["location"])] = (
            float(r["fdC_sub_pct"]), float(r["fdC_proj_pct"]), float(r["snr0_dB"]), float(r["snr0p_dB"])
        )

    delta_fdC_dB = []
    delta_fdCp_dB = []
    for _, r in df.iterrows():
        a_fdc, a_fdcp, _, _ = anchor_lookup[(r["geometry"], r["anchor_id"], int(r["diam_mm"]), r["location"])]
        delta_fdC_dB.append(float(20.0 * np.log10(max(r["fdC_sub_pct"], 1e-15) / max(a_fdc, 1e-15))))
        delta_fdCp_dB.append(float(20.0 * np.log10(max(r["fdC_proj_pct"], 1e-15) / max(a_fdcp, 1e-15))))
    df["delta_fdC_vs_anchor_dB"] = delta_fdC_dB
    df["delta_fdC_proj_vs_anchor_dB"] = delta_fdCp_dB

    # Save full CSV
    out_full_csv = RES_DIR / "pathsens3d_full.csv"
    df.to_csv(out_full_csv, index=False)
    print(f"\nSaved {out_full_csv} ({len(df)} rows)", flush=True)

    # Step 1.2: Exact parity gate
    parity_report = verify_parity(df)

    # Build Dipole vs 3D FVM comparison CSV (15 cases, 30mm center & front)
    dip_rows = []
    wm_bg = meta["wm"]
    gm_bg = meta["gm"]
    quoted = meta["lit_dipole_quoted"]

    # First compute exact dipole |dC| for every case against WM (and GM if ischemic)
    dip_map = {}
    for c in cases:
        d_wm = cl.mw_dipole_delta_c(c.sigma_f1, c.eps_r_f1, c.sigma_f2, c.eps_r_f2, wm_bg[0], wm_bg[1], f1, f2, eps0)
        d_gm = cl.mw_dipole_delta_c(c.sigma_f1, c.eps_r_f1, c.sigma_f2, c.eps_r_f2, gm_bg[0], gm_bg[1], f1, f2, eps0)
        dip_map[c.case_id] = (d_wm, d_gm)

    for c in cases:
        d_wm, d_gm = dip_map[c.case_id]
        a_wm, _ = dip_map[c.anchor_id]
        dip_delta_wm_dB = float(20.0 * np.log10(d_wm["abs_dC"] / a_wm["abs_dC"]))
        q = quoted.get(c.case_id, {})
        row_d = {
            "case_id": c.case_id,
            "group": c.group,
            "anchor_id": c.anchor_id,
            "source_tag": c.source_tag,
            "dipole_bg_primary": c.dipole_bg_tissue,
            "dipole_abs_dC_WM": d_wm["abs_dC"],
            "dipole_phase_dC_WM_deg": d_wm["phase_dC_deg"],
            "dipole_delta_WM_dB": dip_delta_wm_dB,
            "dipole_abs_dC_GM": d_gm["abs_dC"],
            "dipole_phase_dC_GM_deg": d_gm["phase_dC_deg"],
            "lit_report_delta_dB": q.get("delta_dB"),
            "lit_report_abs_dC": q.get("abs_dC_WM", q.get("abs_dC_GM")),
            "lit_report_phase_deg": q.get("phase_dC_WM_deg", q.get("phase_dC_GM_deg")),
        }
        for gn in TARGET_GEOMS:
            for loc in ("center", "front"):
                r = df[(df["geometry"] == gn) & (df["case_id"] == c.case_id) & (df["diam_mm"] == 30) & (df["location"] == loc)].iloc[0]
                pfx = f"{gn}_{loc}"
                row_d[f"{pfx}_fdC_pct"] = float(r["fdC_sub_pct"])
                row_d[f"{pfx}_fdC_proj_pct"] = float(r["fdC_proj_pct"])
                row_d[f"{pfx}_snr0p_dB"] = float(r["snr0p_dB"])
                row_d[f"{pfx}_phase_deg"] = float(r["phase_deg"])
                row_d[f"{pfx}_delta_3d_dB"] = float(r["delta_fdC_vs_anchor_dB"])
                row_d[f"{pfx}_delta_3d_proj_dB"] = float(r["delta_fdC_proj_vs_anchor_dB"])
                row_d[f"{pfx}_err_3d_minus_dip_dB"] = float(r["delta_fdC_vs_anchor_dB"]) - dip_delta_wm_dB
        dip_rows.append(row_d)

    df_dip = pd.DataFrame(dip_rows)
    out_dip_csv = RES_DIR / "pathsens3d_dipole_vs_3dfvm.csv"
    df_dip.to_csv(out_dip_csv, index=False)
    print(f"Saved {out_dip_csv} ({len(df_dip)} rows)", flush=True)

    total_wall_s = time.perf_counter() - t_start
    run_meta = {
        "seed": SEED,
        "total_wall_s": round(total_wall_s, 2),
        "sweep_wall_s": round(time.perf_counter() - t_sweep, 2),
        "vox_wall_s": round(t_vox, 2),
        "vox_cached": bool(used_cache),
        "probe_cold_100k_s": round(dt_cold, 3),
        "probe_warm_30mm_100k_s": round(dt_warm, 3),
        "n_cases": len(cases),
        "n_configs_per_geom": len(configs),
        "n_total_lesion_pairs": len(df),
        "n_total_linear_solves": 4 + 2 * len(df),
        "fallback_tol_count": fallback_count,
        "max_rel_res_all_lesions": max_rel_res_all,
        "max_recip_err_all_lesions": max_recip_all,
        "max_gauge_err_all_lesions": max_gauge_all,
        "rss_mb_end": round(get_rss_mb(), 1),
        "baselines": baseline_stats,
        "parity": parity_report,
        "derived_params": {
            "wm_sig_ratio_100k_10k": meta["wm_sig_ratio_100k_10k"],
            "clot_over_wm_50k_yang2017": meta["clot_over_wm_50k_yang2017"],
            "er_mult_218": meta["er_mult_218"],
            "er_mult_145": meta["er_mult_145"],
        },
        "mesh_file": str(MSH_PATH.relative_to(REPO_DIR)),
        "mesh_md5_expected": EXPECTED_MD5,
    }
    (RES_DIR / "run_metadata.json").write_text(json.dumps(run_meta, indent=2))
    print(f"\n=== ALL 3D FVM SOLVES COMPLETE in {total_wall_s:.1f}s | max_rel_res={max_rel_res_all:.2e} | fallbacks={fallback_count} ===", flush=True)


if __name__ == "__main__":
    main()
