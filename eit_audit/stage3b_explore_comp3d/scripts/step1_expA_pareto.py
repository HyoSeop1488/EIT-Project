#!/usr/bin/env python3
"""Step 1 — Exp A: Numerator/Denominator Decomposition & Missing Jitter Audit.

Covers G1, G2a, G2b across adj_d1, skip5_d6, opp_unique_d8 (plus hybrid_full bonus).
Reuses cached baselines & caches lesion U1/U2 matrices for Exp B & Exp C.
Saves:
  results/expA_signal_decomp.csv
  results/expA_adjoint_vs_nl.csv
  results/expA_protocol_pareto.csv
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import comp3d_common as cc  # noqa: E402

SEED = 42
N_DRAWS = 40
PRIOR_EXP2_CSV = cc.REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "results" / "exp2_electrode_geometries.csv"


def main():
    t0 = time.perf_counter()
    grid, diel, locs2 = cc.load_grid_and_diel()
    bases = cc.load_or_build_baselines(grid, diel, need_extra=True)
    protos = cc.build_protocols(cc.PROT_ALL)

    # 1. Solve / load shared lesion library (D1, yang_z)
    diams = (20, 30)
    locs = ("center", "front", "left_Y+")
    paths = ("glioblastoma_disp", "hemorrhage_clotted", "vasogenic_edema")
    print("=== EXP A.1: LOADING/SOLVING SHARED LESION LIBRARY (D1, yang_z) ===", flush=True)
    lesions = cc.load_or_solve_lesions(grid, diel, locs2, bases, cc.GEOMS, diams, locs, paths)

    # 2. Signal decomposition (raw numerator, denominator, ADC dynamic range)
    decomp_rows = []
    for gn in cc.GEOMS:
        b = bases[(gn, "D1", "yang_z")]
        v1_b = cc.extract_all_protocols(b["U1"], protos)
        v2_b = cc.extract_all_protocols(b["U2"], protos)
        for diam in diams:
            for loc in locs:
                cxyz = locs2["20mm"][loc]["center_mm"] + [56.0]
                mask = cc.make_sphere_mask_brain(grid, cxyz, float(diam))
                n_vox = int(mask.sum())
                vol_3d = n_vox * (grid.spacing_mm ** 3)
                for pn in paths:
                    U1_l, U2_l = lesions[(gn, diam, loc, pn)]
                    v1_l = cc.extract_all_protocols(U1_l, protos)
                    v2_l = cc.extract_all_protocols(U2_l, protos)
                    for pr in cc.PROT_ALL:
                        r1, r2 = v1_b[pr], v2_b[pr]
                        l1, l2 = v1_l[pr], v2_l[pr]
                        n1 = float(np.linalg.norm(r1))
                        n2 = float(np.linalg.norm(r2))
                        a1, a2 = np.abs(r1), np.abs(r2)
                        cal = cc.calibrate_ci_complex(l1, l2, r1, r2)
                        dv1 = l1 - r1
                        dv2 = l2 - r2
                        ddv_c = cal["ddv_fd_c"]
                        m = cc.compute_fd_metrics(r1, r2, l1, l2)
                        decomp_rows.append({
                            "geometry": gn,
                            "protocol": pr,
                            "n_ch": int(len(r2)),
                            "diam_mm": int(diam),
                            "location": loc,
                            "pathology": pn,
                            "n_vox": n_vox,
                            "vol_3d_mm3": round(vol_3d, 1),
                            "norm_Uref10k": n1,
                            "norm_Uref100k": n2,
                            "min_abs_Uref100k": float(a2.min()),
                            "p5_abs_Uref100k": float(np.percentile(a2, 5)),
                            "med_abs_Uref100k": float(np.median(a2)),
                            "max_abs_Uref100k": float(a2.max()),
                            "adc_dr_100k_dB": float(20.0 * np.log10(a2.max() / max(a2.min(), 1e-30))),
                            "adc_dr_10k_dB": float(20.0 * np.log10(a1.max() / max(a1.min(), 1e-30))),
                            "norm_dU10k": float(np.linalg.norm(dv1)),
                            "norm_dU100k": float(np.linalg.norm(dv2)),
                            "norm_ddU_fdC": float(np.linalg.norm(ddv_c)),
                            "td_10k_pct": m["td_10k_pct"],
                            "td_100k_pct": m["td_100k_pct"],
                            "fdW_sub_pct": m["fdW_sub_pct"],
                            "fdC_sub_pct": m["fdC_sub_pct"],
                            "phase_deg": m["phase_deg"],
                            "snr_0db_dB": m["snr_0db_dB"],
                            "snr_10db_dB": m["snr_10db_dB"],
                        })

    df_dec = pd.DataFrame(decomp_rows)
    df_dec.to_csv(cc.RES_DIR / "expA_signal_decomp.csv", index=False)

    # Exact parity check against prior exp2_electrode_geometries.csv
    df_prior = pd.read_csv(PRIOR_EXP2_CSV)
    print("\n=== PARITY CHECK vs stage3b_explore_fdeit3d/exp2_electrode_geometries.csv ===", flush=True)
    for gn, pr, expected in [("G2b", "adj_d1", 0.028521), ("G1", "skip5_d6", 0.003585)]:
        row_new = df_dec[(df_dec["geometry"] == gn) & (df_dec["protocol"] == pr) & (df_dec["diam_mm"] == 20) & (df_dec["location"] == "center") & (df_dec["pathology"] == "glioblastoma_disp")].iloc[0]
        row_old = df_prior[(df_prior["geometry"] == gn) & (df_prior["protocol"] == pr) & (df_prior["diam_mm"] == 20) & (df_prior["location"] == "center") & (df_prior["pathology"] == "glioblastoma_disp")].iloc[0]
        diff = abs(float(row_new["fdC_sub_pct"]) - float(row_old["fdC_sub_pct"]))
        print(f"  {gn:3s} {pr:10s}: new={row_new['fdC_sub_pct']:.6f}% old={row_old['fdC_sub_pct']:.6f}% |diff|={diff:.2e}% (ref_rounded={expected:.6f}%)")
        assert diff < 1e-6, f"Parity mismatch on {gn} {pr}: {diff}"

    # Print decomposition insight for 20mm center GBM_disp
    print("\n=== NUMERATOR / DENOMINATOR DECOMPOSITION (20 mm center GBM_disp) ===", flush=True)
    sub20 = df_dec[(df_dec["diam_mm"] == 20) & (df_dec["location"] == "center") & (df_dec["pathology"] == "glioblastoma_disp")]
    for _, r in sub20.iterrows():
        print(
            f"  {r['geometry']:3s} {r['protocol']:14s}: ||U2||={r['norm_Uref100k']:7.2f} ||dU2||={r['norm_dU100k']:.4e} "
            f"||ddU_fdC||={r['norm_ddU_fdC']:.4e} fdC={r['fdC_sub_pct']:.5f}% ({r['snr_0db_dB']:.2f}dB) "
            f"min|U2|={r['min_abs_Uref100k']:.3f} DR={r['adc_dr_100k_dB']:.1f}dB"
        )

    # Helper to lookup lesion signals for SAR
    sig_fdc = {}
    sig_td100 = {}
    dr_map = {}
    for _, r in df_dec.iterrows():
        k = (r["geometry"], r["protocol"], int(r["diam_mm"]), r["location"], r["pathology"])
        sig_fdc[k] = float(r["fdC_sub_pct"])
        sig_td100[k] = float(r["td_100k_pct"])
        dr_map[(r["geometry"], r["protocol"])] = float(r["adc_dr_100k_dB"])

    # 3. Adjoint Jacobians + Nonlinear cross-check + Full Exp 3 jitter/contact
    rng = np.random.default_rng(SEED)
    draws_t = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))
    draws_t_async = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))
    draws_z = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))

    pareto_rows = []
    val_rows = []
    fault_cache_path = cc.CACHE_DIR / "_cache_comp3d_faults.npz"
    fault_store = dict(np.load(fault_cache_path)) if fault_cache_path.exists() else {}
    f_dirty = False
    warmed = False

    def _solve_and_cache(key_prefix, gn, gam1, gam2, patches, z1_v, z2_v, x0_1, x0_2):
        nonlocal f_dirty, warmed
        k1, k2 = f"{key_prefix}_U1", f"{key_prefix}_U2"
        if k1 in fault_store and k2 in fault_store:
            return fault_store[k1], fault_store[k2]
        if not warmed:
            cc.warmup_solver(grid, gam1, patches, z1_v)
            warmed = True
        A1 = cc.assemble_fvm_cem_complex(grid, gam1, patches, z1_v)
        U1, _, st1 = cc.solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=cc.OMEGA, x0_mat=x0_1, rtol=cc.RTOL)
        A2 = cc.assemble_fvm_cem_complex(grid, gam2, patches, z2_v)
        U2, _, st2 = cc.solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=cc.OMEGA, x0_mat=x0_2, rtol=cc.RTOL)
        assert st1["max_rel_res"] <= 1e-9 and st2["max_rel_res"] <= 1e-9
        fault_store[k1], fault_store[k2] = U1, U2
        f_dirty = True
        return U1, U2

    for gn in cc.GEOMS:
        th0, zs0, _ = cc.make_geom_coords(gn)
        p_nom, _ = cc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
        for z_mode in ("flat_z", "yang_z"):
            b = bases[(gn, "D1", z_mode)]
            v1_b = cc.extract_all_protocols(b["U1"], protos)
            v2_b = cc.extract_all_protocols(b["U2"], protos)
            n1 = {p: float(np.linalg.norm(v1_b[p])) for p in cc.PROT_ALL}
            n2 = {p: float(np.linalg.norm(v2_b[p])) for p in cc.PROT_ALL}
            ac_b = {p: complex(np.vdot(v1_b[p], v2_b[p]) / np.vdot(v1_b[p], v1_b[p])) for p in cc.PROT_ALL}
            c_b = {p: v2_b[p] / v1_b[p] for p in cc.PROT_ALL}

            tj = time.perf_counter()
            J1_th, J1_ax, _ = cc.build_adjoint_jacobians_all(grid, b["gam1"], b["X1"], th0, zs0, b["z1"], diel["a_elec_m2"])
            J2_th, J2_ax, _ = cc.build_adjoint_jacobians_all(grid, b["gam2"], b["X2"], th0, zs0, b["z2"], diel["a_elec_m2"])
            Jv1_th = {p: np.stack([cc.extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in cc.PROT_ALL}
            Jv2_th = {p: np.stack([cc.extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in cc.PROT_ALL}
            Jv1_ax = {p: np.stack([cc.extract_all_protocols(J1_ax[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in cc.PROT_ALL}
            Jv2_ax = {p: np.stack([cc.extract_all_protocols(J2_ax[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in cc.PROT_ALL}
            print(f"\n--- {gn} / {z_mode}: Jacobians built in {time.perf_counter()-tj:.2f}s ---", flush=True)

            # Adjoint vs Nonlinear spot-check (yang_z only, draw #0)
            if z_mode == "yang_z":
                checks = [("tangential", 0.25), ("tangential", 0.50), ("axial", 0.5), ("axial", 1.0)]
                for jtype, lvl in checks:
                    if jtype == "tangential":
                        dth = np.deg2rad(lvl) * draws_t[0]
                        dz = np.zeros(16)
                        dv1_lin = {p: dth @ Jv1_th[p] for p in cc.PROT_ALL}
                        dv2_lin = {p: dth @ Jv2_th[p] for p in cc.PROT_ALL}
                    else:
                        dth = np.zeros(16)
                        dz = lvl * draws_z[0]
                        dv1_lin = {p: dz @ Jv1_ax[p] for p in cc.PROT_ALL}
                        dv2_lin = {p: dz @ Jv2_ax[p] for p in cc.PROT_ALL}
                    pj, _ = cc.build_smooth_electrodes(grid, th0 + dth, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
                    key_p = f"nlchk_{gn}_{jtype}_{lvl}_d0"
                    U1j, U2j = _solve_and_cache(key_p, gn, b["gam1"], b["gam2"], pj, b["z1"], b["z2"], b["X1"], b["X2"])
                    v1j = cc.extract_all_protocols(U1j, protos)
                    v2j = cc.extract_all_protocols(U2j, protos)
                    for p in cc.PROT_ALL:
                        nl_td = 100.0 * float(np.linalg.norm(v2j[p] - v2_b[p])) / n2[p]
                        ln_td = 100.0 * float(np.linalg.norm(dv2_lin[p])) / n2[p]
                        nl_fdc = 100.0 * float(np.linalg.norm(v2j[p] - c_b[p] * v1j[p])) / n2[p]
                        ln_fdc = 100.0 * float(np.linalg.norm(dv2_lin[p] - c_b[p] * dv1_lin[p])) / n2[p]
                        val_rows.append({
                            "geometry": gn, "z_mode": z_mode, "jitter_type": jtype, "level": lvl, "protocol": p,
                            "nl_td100_pct": nl_td, "adj_td100_pct": ln_td, "td_rel_err": abs(nl_td - ln_td) / max(nl_td, 1e-12),
                            "nl_fdC_pct": nl_fdc, "adj_fdC_pct": ln_fdc, "fdC_rel_err": abs(nl_fdc - ln_fdc) / max(nl_fdc, 1e-12),
                        })
                    print(f"  VERIFY {gn} {jtype:10s} ±{lvl}: adj_d1 fdC err={val_rows[-4]['fdC_rel_err']*100:.2f}% | skip5 err={val_rows[-3]['fdC_rel_err']*100:.2f}% | opp8 err={val_rows[-2]['fdC_rel_err']*100:.2f}%", flush=True)

            # n=40 jitter sweeps
            sweeps = [
                ("tangential_sim", 0.25, "deg"),
                ("tangential_sim", 0.50, "deg"),
                ("tangential_sim", 1.50, "deg"),
                ("tangential_async", 0.50, "deg"),
                ("axial_sim", 0.5, "mm"),
                ("axial_sim", 1.0, "mm"),
                ("axial_sim", 2.0, "mm"),
            ]
            for kind, lvl, unit in sweeps:
                for p in cc.PROT_ALL:
                    td10s, td100s, fdWs, fdCs = [], [], [], []
                    for i in range(N_DRAWS):
                        if kind == "tangential_sim":
                            dth = np.deg2rad(lvl) * draws_t[i]
                            dv1 = dth @ Jv1_th[p]
                            dv2 = dth @ Jv2_th[p]
                        elif kind == "tangential_async":
                            dth1 = np.deg2rad(lvl) * draws_t[i]
                            dth2 = np.deg2rad(lvl) * draws_t_async[i]
                            dv1 = dth1 @ Jv1_th[p]
                            dv2 = dth2 @ Jv2_th[p]
                        else:
                            dz = lvl * draws_z[i]
                            dv1 = dz @ Jv1_ax[p]
                            dv2 = dz @ Jv2_ax[p]
                        td10s.append(100.0 * float(np.linalg.norm(dv1)) / n1[p])
                        td100s.append(100.0 * float(np.linalg.norm(dv2)) / n2[p])
                        fdWs.append(100.0 * float(np.linalg.norm(dv2 - ac_b[p] * dv1)) / n2[p])
                        fdCs.append(100.0 * float(np.linalg.norm(dv2 - c_b[p] * dv1)) / n2[p])
                    med_td10 = float(np.median(td10s))
                    med_td100 = float(np.median(td100s))
                    med_fdW = float(np.median(fdWs))
                    med_fdC = float(np.median(fdCs))
                    pareto_rows.append({
                        "geometry": gn, "z_mode": z_mode, "protocol": p, "condition": kind, "level": lvl, "unit": unit,
                        "n_draws": N_DRAWS, "method": "adjoint_linearized_40draws",
                        "adc_dr_100k_dB": dr_map[(gn, p)],
                        "td10_med_pct": med_td10, "td100_med_pct": med_td100,
                        "fdW_sub_med_pct": med_fdW, "fdC_sub_med_pct": med_fdC,
                        "fdC_sub_p95_pct": float(np.percentile(fdCs, 95)),
                        "suppress_fdC_vs_td100": med_td100 / max(med_fdC, 1e-15),
                        "fdC_masked_med_pct": float("nan"),
                        "sar_fdC_gbm20_ctr": sig_fdc[(gn, p, 20, "center", "glioblastoma_disp")] / max(med_fdC, 1e-15),
                        "sar_fdC_gbm30_ctr": sig_fdc[(gn, p, 30, "center", "glioblastoma_disp")] / max(med_fdC, 1e-15),
                        "sar_fdC_gbm30_frt": sig_fdc[(gn, p, 30, "front", "glioblastoma_disp")] / max(med_fdC, 1e-15),
                        "sar_fdC_hem20_ctr": sig_fdc[(gn, p, 20, "center", "hemorrhage_clotted")] / max(med_fdC, 1e-15),
                        "sar_fdC_hem30_ctr": sig_fdc[(gn, p, 30, "center", "hemorrhage_clotted")] / max(med_fdC, 1e-15),
                        "sar_fdC_hem30_frt": sig_fdc[(gn, p, 30, "front", "hemorrhage_clotted")] / max(med_fdC, 1e-15),
                        "sar_td100_gbm30_ctr": sig_td100[(gn, p, 30, "center", "glioblastoma_disp")] / max(med_td100, 1e-15),
                        "sar_td100_gbm30_frt": sig_td100[(gn, p, 30, "front", "glioblastoma_disp")] / max(med_td100, 1e-15),
                        "sar_td100_hem30_ctr": sig_td100[(gn, p, 30, "center", "hemorrhage_clotted")] / max(med_td100, 1e-15),
                        "sar_td100_hem30_frt": sig_td100[(gn, p, 30, "front", "hemorrhage_clotted")] / max(med_td100, 1e-15),
                    })

            # Contact faults (full nonlinear 3D solves, yang_z)
            if z_mode == "yang_z":
                z1, z2 = b["z1"], b["z2"]
                z1_dry = np.full(16, z1, dtype=np.complex128); z1_dry[0] = 5.0 * z1
                z2_dry = np.full(16, z2, dtype=np.complex128); z2_dry[0] = 5.0 * z2
                faults = [
                    ("1el_5x_10k_only", z1_dry, np.full(16, z2, dtype=np.complex128), True),
                    ("1el_5x_100k_only", np.full(16, z1, dtype=np.complex128), z2_dry, True),
                    ("1el_5x_both_freq", z1_dry, z2_dry, True),
                    ("unif_0.5x_sweat", np.full(16, 0.5 * z1, dtype=np.complex128), np.full(16, 0.5 * z2, dtype=np.complex128), False),
                ]
                for fname, z1_f, z2_f, do_mask in faults:
                    U1f, U2f = _solve_and_cache(f"fault_{gn}_{fname}", gn, b["gam1"], b["gam2"], p_nom, z1_f, z2_f, b["X1"], b["X2"])
                    v1f = cc.extract_all_protocols(U1f, protos)
                    v2f = cc.extract_all_protocols(U2f, protos)
                    for p in cc.PROT_ALL:
                        dv1 = v1f[p] - v1_b[p]
                        dv2 = v2f[p] - v2_b[p]
                        td10 = 100.0 * float(np.linalg.norm(dv1)) / n1[p]
                        td100 = 100.0 * float(np.linalg.norm(dv2)) / n2[p]
                        fdW = 100.0 * float(np.linalg.norm(dv2 - ac_b[p] * dv1)) / n2[p]
                        cal = cc.calibrate_ci_complex(v1f[p], v2f[p], v1_b[p], v2_b[p])
                        fdC = 100.0 * float(np.linalg.norm(cal["ddv_fd_c"])) / n2[p]
                        if do_mask:
                            mk = cc.touching_mask(protos, p, bad_el=0)
                            fdC_mk = 100.0 * float(np.linalg.norm(cal["ddv_fd_c"][mk])) / float(np.linalg.norm(v2_b[p][mk]))
                        else:
                            fdC_mk = float("nan")
                        pareto_rows.append({
                            "geometry": gn, "z_mode": z_mode, "protocol": p, "condition": fname,
                            "level": 5.0 if "1el_5x" in fname else 0.5, "unit": "x",
                            "n_draws": 1, "method": "full_nonlinear_3d",
                            "adc_dr_100k_dB": dr_map[(gn, p)],
                            "td10_med_pct": td10, "td100_med_pct": td100,
                            "fdW_sub_med_pct": fdW, "fdC_sub_med_pct": fdC, "fdC_sub_p95_pct": fdC,
                            "suppress_fdC_vs_td100": td100 / max(fdC, 1e-15),
                            "fdC_masked_med_pct": fdC_mk,
                            "sar_fdC_gbm20_ctr": sig_fdc[(gn, p, 20, "center", "glioblastoma_disp")] / max(fdC, 1e-15),
                            "sar_fdC_gbm30_ctr": sig_fdc[(gn, p, 30, "center", "glioblastoma_disp")] / max(fdC, 1e-15),
                            "sar_fdC_gbm30_frt": sig_fdc[(gn, p, 30, "front", "glioblastoma_disp")] / max(fdC, 1e-15),
                            "sar_fdC_hem20_ctr": sig_fdc[(gn, p, 20, "center", "hemorrhage_clotted")] / max(fdC, 1e-15),
                            "sar_fdC_hem30_ctr": sig_fdc[(gn, p, 30, "center", "hemorrhage_clotted")] / max(fdC, 1e-15),
                            "sar_fdC_hem30_frt": sig_fdc[(gn, p, 30, "front", "hemorrhage_clotted")] / max(fdC, 1e-15),
                            "sar_td100_gbm30_ctr": sig_td100[(gn, p, 30, "center", "glioblastoma_disp")] / max(td100, 1e-15),
                            "sar_td100_gbm30_frt": sig_td100[(gn, p, 30, "front", "glioblastoma_disp")] / max(td100, 1e-15),
                            "sar_td100_hem30_ctr": sig_td100[(gn, p, 30, "center", "hemorrhage_clotted")] / max(td100, 1e-15),
                            "sar_td100_hem30_frt": sig_td100[(gn, p, 30, "front", "hemorrhage_clotted")] / max(td100, 1e-15),
                        })
                    print(f"  FAULT {gn} {fname:18s}: adj_d1={pareto_rows[-4]['fdC_sub_med_pct']:.4f}% skip5={pareto_rows[-3]['fdC_sub_med_pct']:.4f}% opp8={pareto_rows[-2]['fdC_sub_med_pct']:.4f}%", flush=True)

        if f_dirty:
            np.savez(fault_cache_path, **fault_store)
            f_dirty = False

    df_par = pd.DataFrame(pareto_rows)
    df_par.to_csv(cc.RES_DIR / "expA_protocol_pareto.csv", index=False)
    df_val = pd.DataFrame(val_rows)
    df_val.to_csv(cc.RES_DIR / "expA_adjoint_vs_nl.csv", index=False)

    print("\n=== EXP A KEY PARETO SUMMARY (tangential ±0.25° & axial ±0.5 mm, yang_z vs flat_z) ===", flush=True)
    for cond, lvl in [("tangential_sim", 0.25), ("axial_sim", 0.5), ("unif_0.5x_sweat", 0.5)]:
        print(f"\n  Condition: {cond} ({lvl})")
        sub = df_par[(df_par["condition"] == cond) & (df_par["level"] == lvl) & (df_par["protocol"].isin(cc.PROT_TARGET))]
        for _, r in sub.iterrows():
            print(
                f"    {r['geometry']:3s} {r['z_mode']:6s} {r['protocol']:14s}: fdC={r['fdC_sub_med_pct']:.5f}% "
                f"td100={r['td100_med_pct']:.3f}% | SAR_fdC(g30c={r['sar_fdC_gbm30_ctr']:.2f}, h30c={r['sar_fdC_hem30_ctr']:.2f}, h30f={r['sar_fdC_hem30_frt']:.2f}) "
                f"DR={r['adc_dr_100k_dB']:.1f}dB"
            )
    print(f"\nEXP A DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
