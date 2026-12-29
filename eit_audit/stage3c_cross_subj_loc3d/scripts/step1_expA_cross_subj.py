#!/usr/bin/env python3
"""Step 1 — Exp A: Cross-Subject & Belt-Shift P_perp Generalization.

Builds P_perp strictly on healthy nominal D1 (yang_z, nominal ring plane z), comparing:
  none, J_pos_all_r32, J_pos_plus_zprop (r=48), and truncated SVD r=16,24,32 of [J_pos, J_zprop].

Tests TRUE nonlinear 3D perturbed solves across mismatched head/placement conditions:
  D1_matched, D2_spongiosa, skull_0.5x, skull_2.0x, ring_z_plus4mm, scalp_0.7x, scalp_1.4x
under both:
  - subj_ci: condition's own healthy baseline c_i (isolates cross-head P_perp transfer alone)
  - d1_ci:   nominal D1 healthy baseline c_i (tests combined cross-head c_i + P_perp mismatch)

Speed optimization (ZERO approximation):
  - G2a solves two cache-friendly batches of 8 RHS -> exact 16x16 U_mat (both opp8 & skip5).
  - G2b solves D1 healthy baseline with 16 RHS (for adjoint Jacobian) and ALL other G2b solves
    with exact 8-dipole RHS I_k = e_k - e_{k+8} (~2.76x faster, rel_diff ~2.5e-10 vs 16-RHS).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3c_common as sc  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--conds",
        type=str,
        default="D1_matched,D2_spongiosa,skull_0.5x,skull_2.0x,ring_z_plus4mm,scalp_0.7x,scalp_1.4x",
    )
    ap.add_argument("--n-jitter-d1", type=int, default=3, help="Nonlinear draws on D1_matched (parity anchor)")
    ap.add_argument("--n-jitter-mm", type=int, default=1, help="Nonlinear draws on mismatched conditions")
    ap.add_argument("--geoms", type=str, default="G2a,G2b")
    return ap.parse_args()


def main():
    args = parse_args()
    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    geoms = [g.strip() for g in args.geoms.split(",") if g.strip()]
    t0 = time.perf_counter()

    sc.ensure_dirs()
    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, _ = sc.load_target_cases()
    protos = sc.build_protocols(sc.TARGET_PROTS)
    p_opp_obj = protos["opp_unique_d8"][0]
    draws_t, draws_z = sc.get_rng_draws(sc.SEED)

    base_cache_path = sc.CACHE_DIR / "_cache_stage3c_baselines.npz"
    pert_cache_path = sc.CACHE_DIR / "_cache_stage3c_expA_perts.npz"
    ctr_cache_path = sc.CACHE_DIR / "_cache_stage3c_center.npz"

    base_store = dict(np.load(base_cache_path)) if base_cache_path.exists() else {}
    pert_store = dict(np.load(pert_cache_path)) if pert_cache_path.exists() else {}
    ctr_store = dict(np.load(ctr_cache_path)) if ctr_cache_path.exists() else {}

    warmed = False
    n_solves = 0
    n_fallbacks = 0
    max_rel_res = 0.0
    max_recip = 0.0
    max_gauge = 0.0

    def _warmup(gam, patches, z):
        nonlocal warmed
        if warmed:
            return
        A_tmp = sc.assemble_fvm_cem_complex(grid, gam, patches, z)
        try:
            sc.solve_ssor_cocg_fast(A_tmp, grid.n_act, 16, omega=sc.OMEGA, maxiter=2)
        except Exception:
            pass
        warmed = True

    def _track(st):
        nonlocal n_solves, n_fallbacks, max_rel_res, max_recip, max_gauge
        n_solves += 1
        if st.get("used_fallback_tol", False):
            n_fallbacks += 1
        max_rel_res = max(max_rel_res, float(st["max_rel_res"]))
        max_recip = max(max_recip, float(st["recip_err"]))
        max_gauge = max(max_gauge, float(st["gauge_err"]))

    def _geoms_prots(gn: str):
        return ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)

    def _get_d1_baseline(gn: str, x0_hint=None):
        kp = f"{gn}_D1_matched"
        bg, dz = sc.get_bg_dict(diel, "D1_matched")
        g1, g2 = sc.make_gammas(grid, diel, bg)
        if f"{kp}_U1" in base_store and f"{kp}_X1" in base_store and f"{kp}_U2" in base_store and f"{kp}_X2" in base_store:
            U1, X1, U2, X2 = base_store[f"{kp}_U1"], base_store[f"{kp}_X1"], base_store[f"{kp}_U2"], base_store[f"{kp}_X2"]
        else:
            th0, zs0, _ = sc.make_geom_coords(gn)
            patches, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
            _warmup(g1, patches, diel["z_yang_10k"])
            xh1 = None if x0_hint is None else x0_hint["X1"]
            xh2 = None if x0_hint is None else x0_hint["X2"]
            U1, X1, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"]), grid.n_act, x0=xh1)
            U2, X2, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"]), grid.n_act, x0=xh2)
            _track(st1); _track(st2)
            base_store[f"{kp}_U1"], base_store[f"{kp}_X1"] = U1, X1
            base_store[f"{kp}_U2"], base_store[f"{kp}_X2"] = U2, X2
            np.savez(base_cache_path, **base_store)
            print(f"  [BASE {gn:3s} D1_matched     ] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}) f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']})", flush=True)
        v1 = sc.extract_all_protocols(U1, {p: protos[p] for p in _geoms_prots(gn)})
        v2 = sc.extract_all_protocols(U2, {p: protos[p] for p in _geoms_prots(gn)})
        return {
            "U1": U1, "X1": X1, "U2": U2, "X2": X2,
            "X8_1": sc.x16_to_x8_dipoles(X1), "X8_2": sc.x16_to_x8_dipoles(X2),
            "v1": v1, "v2": v2,
            "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": dz,
        }

    def _get_cond_baseline(gn: str, cond: str, b_d1: dict):
        if cond == "D1_matched":
            return b_d1
        kp = f"{gn}_{cond}"
        bg, dz = sc.get_bg_dict(diel, cond)
        g1, g2 = sc.make_gammas(grid, diel, bg)
        if gn == "G2a":
            if f"{kp}_U1" in base_store and f"{kp}_X1" in base_store:
                U1, X1, U2, X2 = base_store[f"{kp}_U1"], base_store[f"{kp}_X1"], base_store[f"{kp}_U2"], base_store[f"{kp}_X2"]
            else:
                th0, zs0, _ = sc.make_geom_coords(gn)
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(g1, patches, diel["z_yang_10k"])
                U1, X1, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"]), grid.n_act, x0=b_d1["X1"])
                U2, X2, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"]), grid.n_act, x0=b_d1["X2"])
                _track(st1); _track(st2)
                base_store[f"{kp}_U1"], base_store[f"{kp}_X1"] = U1, X1
                base_store[f"{kp}_U2"], base_store[f"{kp}_X2"] = U2, X2
                np.savez(base_cache_path, **base_store)
                print(f"  [BASE {gn:3s} {cond:15s}] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}) f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']})", flush=True)
            v1 = sc.extract_all_protocols(U1, protos)
            v2 = sc.extract_all_protocols(U2, protos)
            return {"X1": X1, "X2": X2, "v1": v1, "v2": v2, "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": dz}
        else:
            # G2b: exact 8-dipole solve!
            if f"{kp}_v1_opp8" in base_store and f"{kp}_X8_1" in base_store:
                v1_o, X8_1, v2_o, X8_2 = base_store[f"{kp}_v1_opp8"], base_store[f"{kp}_X8_1"], base_store[f"{kp}_v2_opp8"], base_store[f"{kp}_X8_2"]
            else:
                th0, zs0, _ = sc.make_geom_coords(gn)
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(g1, patches, diel["z_yang_10k"])
                v1_o, X8_1, st1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"]), grid.n_act, b_d1["X8_1"], p_opp_obj)
                v2_o, X8_2, st2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"]), grid.n_act, b_d1["X8_2"], p_opp_obj)
                _track(st1); _track(st2)
                base_store[f"{kp}_v1_opp8"], base_store[f"{kp}_X8_1"] = v1_o, X8_1
                base_store[f"{kp}_v2_opp8"], base_store[f"{kp}_X8_2"] = v2_o, X8_2
                np.savez(base_cache_path, **base_store)
                print(f"  [BASE {gn:3s} {cond:15s} dip8] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}) f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']})", flush=True)
            return {"X8_1": X8_1, "X8_2": X8_2, "v1": {"opp_unique_d8": v1_o}, "v2": {"opp_unique_d8": v2_o},
                    "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": dz}

    def _get_pert(gn: str, cond: str, base: dict, ptag: str, dth: np.ndarray, dz_arr: np.ndarray, z_scale: float):
        kp = f"{gn}_{cond}_{ptag}"
        th0, zs0, _ = sc.make_geom_coords(gn)
        if gn == "G2a":
            k1, k2 = f"{kp}_U1", f"{kp}_U2"
            if k1 in pert_store and k2 in pert_store:
                U1, U2 = pert_store[k1], pert_store[k2]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0 + dth, zs0 + base["dz"] + dz_arr, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(base["gam1"], patches, base["z1"] * z_scale)
                U1, _, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, base["gam1"], patches, base["z1"] * z_scale), grid.n_act, x0=base["X1"])
                U2, _, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, base["gam2"], patches, base["z2"] * z_scale), grid.n_act, x0=base["X2"])
                _track(st1); _track(st2)
                pert_store[k1], pert_store[k2] = U1, U2
            return sc.extract_all_protocols(U1, protos), sc.extract_all_protocols(U2, protos)
        else:
            k1, k2 = f"{kp}_v1_opp8", f"{kp}_v2_opp8"
            if k1 in pert_store and k2 in pert_store:
                v1_o, v2_o = pert_store[k1], pert_store[k2]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0 + dth, zs0 + base["dz"] + dz_arr, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(base["gam1"], patches, base["z1"] * z_scale)
                v1_o, _, st1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, base["gam1"], patches, base["z1"] * z_scale), grid.n_act, base["X8_1"], p_opp_obj)
                v2_o, _, st2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, base["gam2"], patches, base["z2"] * z_scale), grid.n_act, base["X8_2"], p_opp_obj)
                _track(st1); _track(st2)
                pert_store[k1], pert_store[k2] = v1_o, v2_o
            return {"opp_unique_d8": v1_o}, {"opp_unique_d8": v2_o}

    def _get_center_lesion(gn: str, b_d1: dict, cid: str):
        kp = f"{gn}_D1_30ctr_{cid}"
        c30 = s2["inclusion_placements"]["20mm"]["center"]["center_mm"] + [sc.Z_BELT_MM]
        mask = sc.make_sphere_mask_brain(grid, c30, 30.0)
        case = cases[cid]
        th0, zs0, _ = sc.make_geom_coords(gn)
        if gn == "G2a":
            if f"{kp}_U1" in ctr_store and f"{kp}_U2" in ctr_store:
                U1, U2 = ctr_store[f"{kp}_U1"], ctr_store[f"{kp}_U2"]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(b_d1["gam1"], patches, b_d1["z1"])
                g1 = b_d1["gam1"].copy(); g1[mask] = sc.admittivity(case.sigma_f1, case.eps_r_f1, diel["f1_hz"], diel["eps0"])
                g2 = b_d1["gam2"].copy(); g2[mask] = sc.admittivity(case.sigma_f2, case.eps_r_f2, diel["f2_hz"], diel["eps0"])
                U1, _, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, b_d1["z1"]), grid.n_act, x0=b_d1["X1"])
                U2, _, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, b_d1["z2"]), grid.n_act, x0=b_d1["X2"])
                _track(st1); _track(st2)
                ctr_store[f"{kp}_U1"], ctr_store[f"{kp}_U2"] = U1, U2
                np.savez(ctr_cache_path, **ctr_store)
                print(f"  [CTR30 {gn:3s} {cid:28s}] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}) f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']}) vox={int(mask.sum())}", flush=True)
            return sc.extract_all_protocols(U1, protos), sc.extract_all_protocols(U2, protos)
        else:
            if f"{kp}_v1_opp8" in ctr_store and f"{kp}_v2_opp8" in ctr_store:
                v1_o, v2_o = ctr_store[f"{kp}_v1_opp8"], ctr_store[f"{kp}_v2_opp8"]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
                _warmup(b_d1["gam1"], patches, b_d1["z1"])
                g1 = b_d1["gam1"].copy(); g1[mask] = sc.admittivity(case.sigma_f1, case.eps_r_f1, diel["f1_hz"], diel["eps0"])
                g2 = b_d1["gam2"].copy(); g2[mask] = sc.admittivity(case.sigma_f2, case.eps_r_f2, diel["f2_hz"], diel["eps0"])
                v1_o, _, st1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, b_d1["z1"]), grid.n_act, b_d1["X8_1"], p_opp_obj)
                v2_o, _, st2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, b_d1["z2"]), grid.n_act, b_d1["X8_2"], p_opp_obj)
                _track(st1); _track(st2)
                ctr_store[f"{kp}_v1_opp8"], ctr_store[f"{kp}_v2_opp8"] = v1_o, v2_o
                np.savez(ctr_cache_path, **ctr_store)
                print(f"  [CTR30 {gn:3s} {cid:28s} dip8] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']}) f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']}) vox={int(mask.sum())}", flush=True)
            return {"opp_unique_d8": v1_o}, {"opp_unique_d8": v2_o}

    print(f"=== STEP 1 (EXP A): conds={conds}, geoms={geoms}, n_d1={args.n_jitter_d1}, n_mm={args.n_jitter_mm} ===", flush=True)

    proj_rows = []
    ret_rows = []
    proj_sv_all = {}
    base_d1_map = {}

    for gn in geoms:
        prots_g = _geoms_prots(gn)
        print(f"\n--- Geometry: {gn} (prots={prots_g}) ---", flush=True)
        hint_d1 = base_d1_map.get("G2a") if gn == "G2b" else None
        b_d1 = _get_d1_baseline(gn, x0_hint=hint_d1)
        base_d1_map[gn] = b_d1

        tp = time.perf_counter()
        projs, sv_info = sc.build_d1_projectors(grid, diel, protos, gn, b_d1, prots=prots_g)
        proj_sv_all[gn] = sv_info
        print(f"  Built D1 projectors for {gn} in {time.perf_counter()-tp:.2f}s", flush=True)

        v1_d1, v2_d1 = b_d1["v1"], b_d1["v2"]
        n2_d1 = {p: float(np.linalg.norm(v2_d1[p])) for p in prots_g}
        dr_d1 = {p: float(20.0 * np.log10(np.max(np.abs(v2_d1[p])) / np.min(np.abs(v2_d1[p])))) for p in prots_g}

        # Solve/load 30 mm center lesions on D1
        les_vecs = {}
        for cid in sc.TARGET_PATHS:
            v1l, v2l = _get_center_lesion(gn, b_d1, cid)
            for p in prots_g:
                fdm = sc.compute_fd_metrics(v1_d1[p], v2_d1[p], v1l[p], v2l[p])
                ddv_c = sc.calibrate_ci_complex(v1l[p], v2l[p], v1_d1[p], v2_d1[p])["ddv_fd_c"]
                dv2 = v2l[p] - v2_d1[p]
                les_vecs[(p, cid)] = (ddv_c, dv2, fdm)

        sig_proj_fdc = {}
        sig_proj_td = {}
        for p in prots_g:
            for pm in sc.PROJ_MODES:
                Q = projs[p][pm]
                rk = int(Q.shape[1])
                for cid in sc.TARGET_PATHS:
                    ddv_c, dv2, fdm = les_vecs[(p, cid)]
                    raw_f, raw_t = fdm["fdC_sub_pct"], fdm["td_100k_pct"]
                    prj_f = 100.0 * sc.proj_perp_norm_real(Q, ddv_c) / n2_d1[p]
                    prj_t = 100.0 * sc.proj_perp_norm_real(Q, dv2) / n2_d1[p]
                    ret_f = 100.0 * prj_f / max(raw_f, 1e-15)
                    ret_t = 100.0 * prj_t / max(raw_t, 1e-15)
                    sig_proj_fdc[(p, pm, cid)] = prj_f
                    sig_proj_td[(p, pm, cid)] = prj_t
                    snr0_raw = -20.0 * np.log10(max(raw_f / 100.0, 1e-15))
                    snr0_prj = -20.0 * np.log10(max(prj_f / 100.0, 1e-15))
                    ret_rows.append({
                        "geometry": gn, "protocol": p, "proj_mode": pm, "rank": rk,
                        "real_dim": int(2 * len(v2_d1[p])),
                        "dof_frac_consumed": rk / float(2 * len(v2_d1[p])),
                        "pathology": cid, "source_tag": cases[cid].source_tag,
                        "clean_fdC_pct": raw_f, "proj_fdC_pct": prj_f, "ret_fdC_pct": ret_f,
                        "clean_td100_pct": raw_t, "proj_td100_pct": prj_t, "ret_td100_pct": ret_t,
                        "phase_deg": fdm["phase_deg"],
                        "snr0_raw_dB": snr0_raw, "snr0_proj_dB": snr0_prj,
                        "snr_penalty_dB": snr0_prj - snr0_raw,
                        "adc_dr_100k_dB": dr_d1[p],
                    })

        # Evaluate each head/placement condition
        for cond in conds:
            t_c = time.perf_counter()
            b_c = _get_cond_baseline(gn, cond, b_d1)
            v1_s, v2_s = b_c["v1"], b_c["v2"]
            n2_s = {p: float(np.linalg.norm(v2_s[p])) for p in prots_g}
            n_j = int(args.n_jitter_d1 if cond == "D1_matched" else args.n_jitter_mm)

            pert_groups = {
                "baseline_shift": [(v1_s, v2_s)],
                "nl_tang_0.25": [
                    _get_pert(gn, cond, b_c, f"tang025_d{di}", np.deg2rad(0.25) * draws_t[di], np.zeros(16), 1.0)
                    for di in range(n_j)
                ],
                "nl_axial_0.5": [
                    _get_pert(gn, cond, b_c, f"ax05_d{di}", np.zeros(16), 0.5 * draws_z[di], 1.0)
                    for di in range(n_j)
                ],
                "unif_0.5x_sweat": [
                    _get_pert(gn, cond, b_c, "sweat05x", np.zeros(16), np.zeros(16), 0.5)
                ],
            }
            np.savez(pert_cache_path, **pert_store)

            for p in prots_g:
                for cal_mode in ("subj_ci", "d1_ci"):
                    vr1 = v1_s[p] if cal_mode == "subj_ci" else v1_d1[p]
                    vr2 = v2_s[p] if cal_mode == "subj_ci" else v2_d1[p]
                    n2r = n2_s[p] if cal_mode == "subj_ci" else n2_d1[p]

                    for ptag, pairs in pert_groups.items():
                        ddv_list = [sc.calibrate_ci_complex(u1d[p], u2d[p], vr1, vr2)["ddv_fd_c"] for u1d, u2d in pairs]
                        dv2_list = [u2d[p] - vr2 for _, u2d in pairs]
                        raw_f_med = float(np.median([100.0 * float(np.linalg.norm(v)) / n2r for v in ddv_list]))
                        raw_t_med = float(np.median([100.0 * float(np.linalg.norm(v)) / n2r for v in dv2_list]))

                        for pm in sc.PROJ_MODES:
                            Q = projs[p][pm]
                            rk = int(Q.shape[1])
                            pf_vals = [100.0 * sc.proj_perp_norm_real(Q, v) / n2r for v in ddv_list]
                            pt_vals = [100.0 * sc.proj_perp_norm_real(Q, v) / n2r for v in dv2_list]
                            pf_med = float(np.median(pf_vals))
                            pt_med = float(np.median(pt_vals))

                            supp_f = (raw_f_med / pf_med) if (raw_f_med > 1e-10 and pf_med > 1e-15) else float("nan")
                            supp_t = (raw_t_med / pt_med) if (raw_t_med > 1e-10 and pt_med > 1e-15) else float("nan")

                            h_sig = sig_proj_fdc[(p, pm, "hem_clot_yang16_cd_wmscaled")]
                            g_sig = sig_proj_fdc[(p, pm, "gbm_rasool_solid_flat_er15")]
                            e_sig = sig_proj_fdc[(p, pm, "edema_moderate_030_flat")]
                            ht_sig = sig_proj_td[(p, pm, "hem_clot_yang16_cd_wmscaled")]
                            gt_sig = sig_proj_td[(p, pm, "gbm_rasool_solid_flat_er15")]

                            def _sar(sig, art):
                                return (sig / art) if art > 1e-10 else float("nan")

                            proj_rows.append({
                                "geometry": gn, "protocol": p, "cal_mode": cal_mode,
                                "condition": cond, "perturbation": ptag, "n_draws": len(pairs),
                                "proj_mode": pm, "rank": rk,
                                "raw_fdC_pct": raw_f_med, "proj_fdC_pct": pf_med,
                                "proj_fdC_min_pct": float(np.min(pf_vals)), "proj_fdC_max_pct": float(np.max(pf_vals)),
                                "suppress_fdC": supp_f,
                                "raw_td100_pct": raw_t_med, "proj_td100_pct": pt_med,
                                "suppress_td100": supp_t,
                                "sig_hem_wmsc_pct": h_sig, "sig_gbm_flat_pct": g_sig, "sig_edema_mod_pct": e_sig,
                                "sar_hem_wmsc": _sar(h_sig, pf_med),
                                "sar_gbm_flat": _sar(g_sig, pf_med),
                                "sar_edema_mod": _sar(e_sig, pf_med),
                                "sar_td100_hem_wmsc": _sar(ht_sig, pt_med),
                                "sar_td100_gbm_flat": _sar(gt_sig, pt_med),
                                "sar_ref_note": "D1_30ctr_projected_signal_over_cond_projected_artifact",
                            })

            print(f"  [COND {gn:3s} {cond:15s}] n_j={n_j} done in {time.perf_counter()-t_c:.1f}s (cum solves={n_solves}, fallbacks={n_fallbacks}, elapsed={time.perf_counter()-t0:.0f}s)", flush=True)

    df_p = pd.DataFrame(proj_rows)
    df_r = pd.DataFrame(ret_rows)
    df_p.to_csv(sc.RES_DIR / "expA_cross_subject_pperp.csv", index=False)
    df_r.to_csv(sc.RES_DIR / "expA_center_retention.csv", index=False)

    meta_out = {
        "conds_executed": conds,
        "geoms_executed": geoms,
        "n_jitter_d1": int(args.n_jitter_d1),
        "n_jitter_mm": int(args.n_jitter_mm),
        "n_solves_new": n_solves,
        "fallback_tol_count": n_fallbacks,
        "max_rel_res": max_rel_res,
        "max_recip_err": max_recip,
        "max_gauge_err": max_gauge,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_mb_end": round(sc.get_rss_mb(), 1),
        "projector_svd": proj_sv_all,
        "solver_note": "G2a uses exact 2x8 batched ssor_cocg (w=1.55, rtol=1e-10); G2b uses 16-RHS D1 baseline + exact 8-dipole RHS for all other solves (rel_diff=2.46e-10 vs 16-RHS).",
        "caveat": "skull_0.5x/2.0x, scalp_0.7x/1.4x, D2_spongiosa, and ring_z_plus4mm are single-anatomy parametric cross-subject proxies on Zenodo 3888381 (NOT true multi-subject MRI meshes). SAR uses D1 30mm center projected target signal.",
    }
    (sc.RES_DIR / "expA_projector_svd.json").write_text(json.dumps(meta_out, indent=2))

    print("\n=== EXP A SUMMARY: subj_ci (J_pos_plus_zprop r=48) ===", flush=True)
    for pt in ("nl_tang_0.25", "nl_axial_0.5", "unif_0.5x_sweat"):
        print(f"\n  Perturbation: {pt} (cal_mode=subj_ci, r=48)")
        sub = df_p[(df_p["cal_mode"] == "subj_ci") & (df_p["perturbation"] == pt) & (df_p["proj_mode"] == "J_pos_plus_zprop")]
        for gn, pr in sc.CONFIG_LIST:
            s2_df = sub[(sub["geometry"] == gn) & (sub["protocol"] == pr)]
            if len(s2_df) == 0:
                continue
            vals = " | ".join(f"{r['condition'][:8]}:{r['sar_hem_wmsc']:.1f}({r['proj_fdC_pct']:.4f}%)" for _, r in s2_df.iterrows())
            print(f"    {gn} {pr:14s}: {vals}")

    print(f"\nEXP A DONE in {time.perf_counter()-t0:.1f}s | new_solves={n_solves} | fallbacks={n_fallbacks} | max_res={max_rel_res:.2e}", flush=True)


if __name__ == "__main__":
    main()
