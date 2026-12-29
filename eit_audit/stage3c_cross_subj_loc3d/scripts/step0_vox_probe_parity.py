#!/usr/bin/env python3
"""Step 0: Voxelize (or load cached) 4.0 mm grid, run timing probe, verify parity
anchors vs stage3b_explore_comp3d/pathsens3d, inspect 8-sector brain placements,
and save planned solve budget to logs/step0_plan.txt."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3c_common as sc  # noqa: E402


def main():
    t0 = time.perf_counter()
    sc.ensure_dirs()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log("=== STAGE 3C-CROSSSUBJ-LOC3D — STEP 0 PREFLIGHT, TIMING PROBE & PARITY GATE ===")
    log(f"SEED={sc.SEED} | OMEGA={sc.OMEGA} | RTOL={sc.RTOL} (fallback {sc.RTOL_FALLBACK})")
    log(f"Mesh expected MD5: {sc.EXPECTED_MD5}")
    log(f"RSS start: {sc.get_rss_mb():.1f} MiB")

    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, meta = sc.load_target_cases()
    protos = sc.build_protocols(sc.TARGET_PROTS)
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    log(f"Grid: n_act={grid.n_act:,}, interior_faces={len(grid.pair_i0):,}, bnd_faces={len(grid.bnd_ci):,}, belt_center_xy={center_xy.tolist()}")
    log(f"Target pathologies loaded dynamically via cases_loader.py:")
    for cid, c in cases.items():
        log(f"  {cid:30s}: f1=({c.sigma_f1:.5f}, {c.eps_r_f1:.2f}) f2=({c.sigma_f2:.5f}, {c.eps_r_f2:.2f}) | {c.source_tag}")

    # Check skull/scalp tan(delta) to document scaling choice
    sk1, sk2 = diel["bg_d1"][2][0], diel["bg_d1"][2][1]
    w1, w2 = 2 * np.pi * diel["f1_hz"], 2 * np.pi * diel["f2_hz"]
    log(f"Compact skull tan(delta): 10k={(w1*diel['eps0']*sk1[1])/sk1[0]:.4f}, 100k={(w2*diel['eps0']*sk2[1])/sk2[0]:.4f}")

    # Timing probe & cache D1 healthy baseline for G2a (cold) + G2b (warm)
    cache_base_path = sc.CACHE_DIR / "_cache_stage3c_baselines.npz"
    base_store = dict(np.load(cache_base_path)) if cache_base_path.exists() else {}

    gam_d1_1, gam_d1_2 = sc.make_gammas(grid, diel, diel["bg_d1"])
    th_a, zs_a, desc_a = sc.make_geom_coords("G2a")
    patches_a, _ = sc.build_smooth_electrodes(grid, th_a, zs_a, 5.0, 5.0, diel["a_elec_m2"])

    # Warm up Numba JIT first (2 iters)
    A_tmp = sc.assemble_fvm_cem_complex(grid, gam_d1_1, patches_a, diel["z_yang_10k"])
    try:
        sc.solve_ssor_cocg_fast(A_tmp, grid.n_act, 16, omega=sc.OMEGA, maxiter=2)
    except Exception:
        pass

    log("\n--- TIMING PROBE (G2a D1_matched yang_z, ssor_cocg_fast w=1.55) ---")
    A1_a = sc.assemble_fvm_cem_complex(grid, gam_d1_1, patches_a, diel["z_yang_10k"])
    U1_a, X1_a, st1_a = sc.solve_checked(A1_a, grid.n_act)
    A2_a = sc.assemble_fvm_cem_complex(grid, gam_d1_2, patches_a, diel["z_yang_100k"])
    U2_a, X2_a, st2_a = sc.solve_checked(A2_a, grid.n_act)
    log(f"  COLD healthy G2a D1: f1={st1_a['solve_time_s']:.2f}s (it={st1_a['max_iters']}, res={st1_a['max_rel_res']:.2e}) | "
        f"f2={st2_a['solve_time_s']:.2f}s (it={st2_a['max_iters']}, res={st2_a['max_rel_res']:.2e})")

    base_store["G2a_D1_matched_U1"] = U1_a
    base_store["G2a_D1_matched_X1"] = X1_a
    base_store["G2a_D1_matched_U2"] = U2_a
    base_store["G2a_D1_matched_X2"] = X2_a
    np.savez(cache_base_path, **base_store)

    # Probe warm 30mm center hem_clot_yang16_cd_wmscaled
    c30 = s2["inclusion_placements"]["20mm"]["center"]["center_mm"] + [sc.Z_BELT_MM]
    mask30 = sc.make_sphere_mask_brain(grid, c30, 30.0)
    hc = cases["hem_clot_yang16_cd_wmscaled"]
    g1_hc = gam_d1_1.copy(); g1_hc[mask30] = sc.admittivity(hc.sigma_f1, hc.eps_r_f1, diel["f1_hz"], diel["eps0"])
    g2_hc = gam_d1_2.copy(); g2_hc[mask30] = sc.admittivity(hc.sigma_f2, hc.eps_r_f2, diel["f2_hz"], diel["eps0"])
    U1_hc, _, st1_hc = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1_hc, patches_a, diel["z_yang_10k"]), grid.n_act, x0=X1_a)
    U2_hc, _, st2_hc = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2_hc, patches_a, diel["z_yang_100k"]), grid.n_act, x0=X2_a)
    log(f"  WARM 30mm ctr hem_wmscaled: f1={st1_hc['solve_time_s']:.2f}s (it={st1_hc['max_iters']}) | f2={st2_hc['solve_time_s']:.2f}s (it={st2_hc['max_iters']}) | n_vox={int(mask30.sum())}")

    # Probe warm nl_tang_0.25 draws #0, #1, #2 on G2a D1_matched (exact parity anchor!)
    draws_t, _ = sc.get_rng_draws(sc.SEED)
    nl_times = []
    nl_u_pairs = []
    for di in range(3):
        dth = np.deg2rad(0.25) * draws_t[di]
        pj, _ = sc.build_smooth_electrodes(grid, th_a + dth, zs_a, 5.0, 5.0, diel["a_elec_m2"])
        U1j, _, st1j = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam_d1_1, pj, diel["z_yang_10k"]), grid.n_act, x0=X1_a)
        U2j, _, st2j = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam_d1_2, pj, diel["z_yang_100k"]), grid.n_act, x0=X2_a)
        nl_times.append((st1j["solve_time_s"], st2j["solve_time_s"], st1j["max_iters"], st2j["max_iters"]))
        nl_u_pairs.append((U1j, U2j))
    log(f"  WARM nl_tang_0.25 (n=3): times/iters={nl_times}")

    # Probe warm skull_0.5x baseline + ring_z_plus4mm baseline (for accurate plan!)
    bg_sk, _ = sc.get_bg_dict(diel, "skull_0.5x")
    g1_sk, g2_sk = sc.make_gammas(grid, diel, bg_sk)
    _, _, st1_sk = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1_sk, patches_a, diel["z_yang_10k"]), grid.n_act, x0=X1_a)
    _, _, st2_sk = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2_sk, patches_a, diel["z_yang_100k"]), grid.n_act, x0=X2_a)
    log(f"  WARM skull_0.5x base: f1={st1_sk['solve_time_s']:.2f}s (it={st1_sk['max_iters']}) | f2={st2_sk['solve_time_s']:.2f}s (it={st2_sk['max_iters']})")

    patches_z4, _ = sc.build_smooth_electrodes(grid, th_a, zs_a + 4.0, 5.0, 5.0, diel["a_elec_m2"])
    _, _, st1_z4 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam_d1_1, patches_z4, diel["z_yang_10k"]), grid.n_act, x0=X1_a)
    _, _, st2_z4 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam_d1_2, patches_z4, diel["z_yang_100k"]), grid.n_act, x0=X2_a)
    log(f"  WARM ring_z_plus4mm base: f1={st1_z4['solve_time_s']:.2f}s (it={st1_z4['max_iters']}) | f2={st2_z4['solve_time_s']:.2f}s (it={st2_z4['max_iters']})")

    # Build D1 projectors and run STRICT PARITY GATE
    log("\n--- PARITY GATE vs comp3d / pathsens3d (< 0.5% relative deviation) ---")
    b_a = {"U1": U1_a, "X1": X1_a, "U2": U2_a, "X2": X2_a, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2}
    tp = time.perf_counter()
    projs_a, sv_a = sc.build_d1_projectors(grid, diel, protos, "G2a", b_a)
    log(f"  Built G2a D1 adjoint projectors in {time.perf_counter()-tp:.2f}s")

    v1_b = sc.extract_all_protocols(U1_a, protos)["opp_unique_d8"]
    v2_b = sc.extract_all_protocols(U2_a, protos)["opp_unique_d8"]
    n2_b = float(np.linalg.norm(v2_b))
    adc_dr = 20.0 * np.log10(float(np.max(np.abs(v2_b))) / float(np.min(np.abs(v2_b))))

    v1_h = sc.extract_all_protocols(U1_hc, protos)["opp_unique_d8"]
    v2_h = sc.extract_all_protocols(U2_hc, protos)["opp_unique_d8"]
    fdm = sc.compute_fd_metrics(v1_b, v2_b, v1_h, v2_h)
    ddv_h = sc.calibrate_ci_complex(v1_h, v2_h, v1_b, v2_b)["ddv_fd_c"]
    Qp = projs_a["opp_unique_d8"]["J_pos_plus_zprop"]
    prj_h_pct = 100.0 * sc.proj_perp_norm_real(Qp, ddv_h) / n2_b
    ret_h_pct = 100.0 * prj_h_pct / fdm["fdC_sub_pct"]

    nl_fdc_list = []
    for U1j, U2j in nl_u_pairs:
        v1j = sc.extract_all_protocols(U1j, protos)["opp_unique_d8"]
        v2j = sc.extract_all_protocols(U2j, protos)["opp_unique_d8"]
        ddvj = sc.calibrate_ci_complex(v1j, v2j, v1_b, v2_b)["ddv_fd_c"]
        nl_fdc_list.append(100.0 * sc.proj_perp_norm_real(Qp, ddvj) / n2_b)
    nl_fdc_med = float(np.median(nl_fdc_list))

    checks = [
        ("G2a_opp8_30ctr_hem_wmscaled_fdC_pct", fdm["fdC_sub_pct"], sc.PARITY_ANCHORS["G2a_opp8_30ctr_hem_wmscaled_fdC_pct"]),
        ("G2a_opp8_30ctr_hem_wmscaled_ret_fdC_pct", ret_h_pct, sc.PARITY_ANCHORS["G2a_opp8_30ctr_hem_wmscaled_ret_fdC_pct"]),
        ("G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct", nl_fdc_med, sc.PARITY_ANCHORS["G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct"]),
        ("G2a_opp8_adc_dr_100k_dB", adc_dr, sc.PARITY_ANCHORS["G2a_opp8_adc_dr_100k_dB"]),
    ]
    all_ok = True
    for name, got, ref in checks:
        rel = 100.0 * abs(got - ref) / max(abs(ref), 1e-15)
        ok = rel <= 0.5
        all_ok = all_ok and ok
        log(f"  [{'PASS' if ok else 'FAIL'}] {name:50s}: got={got:.8f} ref={ref:.8f} (rel={rel:.5f}%)")
    assert all_ok, "PARITY GATE FAILED (> 0.5% relative deviation)!"

    # Check 8-sector brain-only placements for 30 mm (and 20 mm info)
    log("\n--- 8-SECTOR BRAIN-ONLY PLACEMENT VERIFICATION (z = 56.0 mm) ---")
    pl30, meta30 = sc.find_8sector_placements(grid, center_xy, z_mm=sc.Z_BELT_MM, diam_mm=30.0)
    log(f"  30 mm: chosen_uniform_r={meta30['chosen_uniform_r_mm']} mm | max_zero_spill_uniform_r={meta30['max_zero_spill_uniform_r_mm']} mm")
    log(f"  30 mm per-sector max zero-spill r (mm): {meta30['max_zero_spill_per_sector_r_mm']}")
    for pl in pl30:
        log(f"    sec{pl['sector_id']} ({pl['angle_deg']:3d} deg): c=({pl['cx_mm']:6.2f},{pl['cy_mm']:6.2f},{pl['cz_mm']:.1f}) "
            f"r={pl['r_mm']:.1f} | geom={pl['n_vox_geom']:3d} brain={pl['n_vox_brain']:3d} (mask={pl['n_vox_mask_brain']:3d}) | "
            f"fill_g={pl['brain_fill_vs_geom']*100:5.1f}% fill_n={pl['brain_fill_vs_nom']*100:5.1f}% | "
            f"WM={pl['wm_frac_of_brain']*100:4.1f}% GM={pl['gm_frac_of_brain']*100:4.1f}% CSF={pl['csf_frac_of_geom']*100:4.1f}% skull={pl['skull_frac_of_geom']*100:3.1f}%")

    pl20, meta20 = sc.find_8sector_placements(grid, center_xy, z_mm=sc.Z_BELT_MM, diam_mm=20.0)
    log(f"  20 mm: chosen_uniform_r={meta20['chosen_uniform_r_mm']} mm | max_zero_spill_uniform_r={meta20['max_zero_spill_uniform_r_mm']} mm")

    # Estimate wall time budget for full plan
    avg_warm_pair = float(np.mean([
        st1_hc["solve_time_s"] + st2_hc["solve_time_s"],
        np.mean([a + b for a, b, _, _ in nl_times]),
    ]))
    avg_base_pair = float(np.mean([
        st1_sk["solve_time_s"] + st2_sk["solve_time_s"],
        st1_z4["solve_time_s"] + st2_z4["solve_time_s"],
    ]))
    log(f"\n--- WALL-TIME PLAN (target < 25 min = 1500 s) ---")
    log(f"  Measured avg warm pair (f1+f2): {avg_warm_pair:.2f} s | avg shifted-head baseline pair: {avg_base_pair:.2f} s")

    # Full Exp A + Exp B counts (remember G2a solves BOTH opp_unique_d8 AND skip5_d6 simultaneously!)
    n_base_pairs = 7 * 2 - 1  # 7 conds x 2 geoms minus G2a D1 already cached
    n_expA_pert_n3 = 7 * 7 * 2  # 7 conds x (3 tang + 3 ax + 1 sweat) x 2 geoms
    n_expA_pert_core = 5 * 7 * 2  # D1, D2, skull_0.5x, skull_2.0x, ring_z+4mm
    n_expA_ctr_les = 3 * 2
    n_expB_30_pairs = 8 * 3 * 2  # 8 sec x 3 path x 2 geoms
    n_expB_20_pairs = 8 * 3 * 2

    est_full_30_only = n_base_pairs * avg_base_pair + n_expA_pert_n3 * avg_warm_pair + (n_expA_ctr_les + n_expB_30_pairs) * avg_warm_pair
    est_core_30_only = (5 * 2 - 1) * avg_base_pair + n_expA_pert_core * avg_warm_pair + (n_expA_ctr_les + n_expB_30_pairs) * avg_warm_pair
    # Also consider mixed n=3 on core + n=1 on scalp OR n=2 on jitter
    n_expA_pert_n2 = 7 * (2 + 2 + 1) * 2
    est_all7_n2_30 = n_base_pairs * avg_base_pair + (n_expA_pert_n2 + n_expA_ctr_les + n_expB_30_pairs) * avg_warm_pair

    log(f"  Option 1 (All 7 conds n=3 + Exp B 30mm G2a+G2b): {n_base_pairs+n_expA_pert_n3+n_expA_ctr_les+n_expB_30_pairs} pairs ({(n_base_pairs+n_expA_pert_n3+n_expA_ctr_les+n_expB_30_pairs)*2} solves) -> est {est_full_30_only/60:.1f} min")
    log(f"  Option 2 (Core 5 conds n=3 + Exp B 30mm G2a+G2b): {9+n_expA_pert_core+n_expA_ctr_les+n_expB_30_pairs} pairs -> est {est_core_30_only/60:.1f} min")
    log(f"  Option 3 (All 7 conds n=2 + Exp B 30mm G2a+G2b): {n_base_pairs+n_expA_pert_n2+n_expA_ctr_les+n_expB_30_pairs} pairs -> est {est_all7_n2_30/60:.1f} min")
    log(f"  20 mm Exp B add-on: +{n_expB_20_pairs} pairs -> +{n_expB_20_pairs*avg_warm_pair/60:.1f} min")

    plan_json = {
        "parity_all_pass": bool(all_ok),
        "parity_checks": [{"name": n, "got": float(g), "ref": float(r), "rel_pct": float(100.0 * abs(g - r) / abs(r))} for n, g, r in checks],
        "placements_30mm": pl30,
        "meta_30mm": meta30,
        "placements_20mm": pl20,
        "meta_20mm": meta20,
        "avg_warm_pair_s": avg_warm_pair,
        "avg_base_pair_s": avg_base_pair,
        "est_all7_n3_30_min": est_full_30_only / 60.0,
        "est_core5_n3_30_min": est_core_30_only / 60.0,
        "est_all7_n2_30_min": est_all7_n2_30 / 60.0,
        "elapsed_s": time.perf_counter() - t0,
        "rss_mb": sc.get_rss_mb(),
        "sv_info_G2a_D1": sv_a,
    }
    (sc.RES_DIR / "step0_probe_and_placements.json").write_text(json.dumps(plan_json, indent=2))
    (sc.LOG_DIR / "step0_plan.txt").write_text("\n".join(lines) + "\n")
    log(f"\nSTEP 0 DONE in {time.perf_counter()-t0:.1f}s | RSS={sc.get_rss_mb():.1f} MiB")


if __name__ == "__main__":
    main()
