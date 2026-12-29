#!/usr/bin/env python3
"""Step 0 — Preflight, Parity Anchor, Born/Adjoint Verification & Timing Probe.

1. Checks MD5 of realistic_tet_mesh_6c.msh.
2. Verifies exact parity anchors vs stage3b_explore_comp3d/pathsens3d & stage3c_cross_subj_loc3d.
3. Confirms cached Exp A draw consistency vs sc.get_rng_draws(42).
4. Builds exact Geselowitz adjoint BrainAdjointModel for G2a & G2b and compares BOTH:
     - S_lin @ delta_gamma  (standard linearized adjoint)
     - exact-face-dg Born   (exact harmonic face conductance delta, zero extra FVM solves)
   against ALL 3 exact nonlinear 30 mm center solves (sign, cosine, rel_diff, mag_ratio).
5. Times fresh G2a/G2b jitter & lesion solves and writes logs/step0_plan.txt + results/expB_born_vs_nonlinear_check.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import loc_stress_common as lsc  # noqa: E402

sc = lsc.sc


def main():
    t0 = time.perf_counter()
    lsc.ensure_dirs()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log("=== STAGE 3C-LOC-STRESS — STEP 0 PREFLIGHT, BORN CHECK & TIMING PROBE ===")
    log(f"SEED={lsc.SEED} | OMEGA={lsc.OMEGA} | RTOL={lsc.RTOL} (fallback {lsc.RTOL_FALLBACK})")
    log(f"RSS start: {sc.get_rss_mb():.1f} MiB")

    # 1. Verify mesh MD5
    assert sc.MSH_PATH.exists(), f"Missing mesh: {sc.MSH_PATH}"
    got_md5 = sc.md5_file(sc.MSH_PATH)
    assert got_md5 == sc.EXPECTED_MD5, f"MD5 mismatch: {got_md5} != {sc.EXPECTED_MD5}"
    log(f"Mesh MD5 OK: {sc.MSH_PATH.name} ({got_md5})")

    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, lit_meta = sc.load_target_cases()
    protos = sc.build_protocols(lsc.TARGET_PROTS)
    p_opp_obj = protos["opp_unique_d8"][0]
    draws_t, draws_z = sc.get_rng_draws(lsc.SEED)
    log(f"Grid: n_act={grid.n_act:,}, interior_faces={len(grid.pair_i0):,}, belt_center_xy={s2['belt_center_mm']}")

    # 2. Load prior caches
    base_store = dict(np.load(lsc.PRIOR_BASE_CACHE))
    pert_store = dict(np.load(lsc.PRIOR_PERT_CACHE))
    ctr_store = dict(np.load(lsc.PRIOR_CTR_CACHE))
    log(f"Prior caches loaded: baselines={len(base_store)} keys, perts={len(pert_store)} keys, ctr30={len(ctr_store)} keys")

    # 3. Verify exact parity anchors
    log("\n--- PARITY ANCHORS (vs comp3d / pathsens3d / stage3c_cross_subj_loc3d) ---")
    gam1_d1, gam2_d1 = sc.make_gammas(grid, diel, diel["bg_d1"])
    b_d1 = {}
    projs_ext = {}
    for gn in lsc.TARGET_GEOMS:
        b = {
            "U1": base_store[f"{gn}_D1_matched_U1"], "X1": base_store[f"{gn}_D1_matched_X1"],
            "U2": base_store[f"{gn}_D1_matched_U2"], "X2": base_store[f"{gn}_D1_matched_X2"],
            "X8_1": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X1"]),
            "X8_2": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X2"]),
            "gam1": gam1_d1, "gam2": gam2_d1,
            "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
        }
        b_d1[gn] = b
        prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
        projs_ext[gn], sv_g = lsc.build_d1_projectors_extended(grid, diel, protos, gn, b, prots=prots_g)
        for p in prots_g:
            log(f"  Projector SVD {gn} {p:14s}: real_dim={sv_g[p]['real_dim']}, cond_pz={sv_g[p]['cond_pz']:.2f}, "
                f"s_max={sv_g[p]['s_max']:.4f}, E16={sv_g[p]['cum_energy_r16']:.4f}, E32={sv_g[p]['cum_energy_r32']:.4f}")

    v1_a = sc.extract_all_protocols(b_d1["G2a"]["U1"], protos)["opp_unique_d8"]
    v2_a = sc.extract_all_protocols(b_d1["G2a"]["U2"], protos)["opp_unique_d8"]
    n2_a = float(np.linalg.norm(v2_a))
    adc_dr = 20.0 * np.log10(float(np.max(np.abs(v2_a))) / float(np.min(np.abs(v2_a))))

    cid_hem = "hem_clot_yang16_cd_wmscaled"
    v1_h = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid_hem}_U1"], protos)["opp_unique_d8"]
    v2_h = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid_hem}_U2"], protos)["opp_unique_d8"]
    fdm_h = sc.compute_fd_metrics(v1_a, v2_a, v1_h, v2_h)
    ddv_h = sc.calibrate_ci_complex(v1_h, v2_h, v1_a, v2_a)["ddv_fd_c"]
    Qp = projs_ext["G2a"]["opp_unique_d8"]["hard"]["J_pos_plus_zprop"]
    prj_h_pct = 100.0 * sc.proj_perp_norm_real(Qp, ddv_h) / n2_a
    ret_h_pct = 100.0 * prj_h_pct / fdm_h["fdC_sub_pct"]

    nl_vals = []
    for di in range(3):
        v1j = sc.extract_all_protocols(pert_store[f"G2a_D1_matched_tang025_d{di}_U1"], protos)["opp_unique_d8"]
        v2j = sc.extract_all_protocols(pert_store[f"G2a_D1_matched_tang025_d{di}_U2"], protos)["opp_unique_d8"]
        ddvj = sc.calibrate_ci_complex(v1j, v2j, v1_a, v2_a)["ddv_fd_c"]
        nl_vals.append(100.0 * sc.proj_perp_norm_real(Qp, ddvj) / n2_a)
    nl_med = float(np.median(nl_vals))

    checks = [
        ("G2a_opp8_30ctr_hem_wmscaled_fdC_pct", fdm_h["fdC_sub_pct"], sc.PARITY_ANCHORS["G2a_opp8_30ctr_hem_wmscaled_fdC_pct"]),
        ("G2a_opp8_30ctr_hem_wmscaled_ret_fdC_pct", ret_h_pct, sc.PARITY_ANCHORS["G2a_opp8_30ctr_hem_wmscaled_ret_fdC_pct"]),
        ("G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct", nl_med, sc.PARITY_ANCHORS["G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct"]),
        ("G2a_opp8_adc_dr_100k_dB", adc_dr, sc.PARITY_ANCHORS["G2a_opp8_adc_dr_100k_dB"]),
    ]
    for name, got, ref in checks:
        rel = 100.0 * abs(got - ref) / max(abs(ref), 1e-15)
        assert rel <= 0.5, f"PARITY FAIL {name}: got={got} ref={ref} rel={rel:.4f}%"
        log(f"  [PASS] {name:50s}: got={got:.8f} ref={ref:.8f} (rel={rel:.5f}%)")

    # 4. Build BrainAdjointModel and verify sign & accuracy vs exact nonlinear 30 mm center solves
    log("\n--- GESELOWITZ ADJOINT SENSITIVITY S BUILD & EXACT NONLINEAR CHECK (30 mm center) ---")
    c30 = s2["inclusion_placements"]["20mm"]["center"]["center_mm"] + [sc.Z_BELT_MM]
    born_report = {"center_xyz_mm": c30, "diam_mm": 30.0, "models": {}}

    for gn in lsc.TARGET_GEOMS:
        tb = time.perf_counter()
        prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
        bm = lsc.BrainAdjointModel(grid, gam1_d1, gam2_d1, b_d1[gn]["X1"], b_d1[gn]["X2"], protos, prots_g)
        dt_b = time.perf_counter() - tb
        log(f"  Built BrainAdjointModel({gn}): n_brain={bm.n_brain:,}, n_faces={bm.n_faces:,}, time={dt_b:.2f}s, RSS={sc.get_rss_mb():.1f} MiB")

        b_idx, bstats = bm.sphere_brain_indices(c30, 30.0)
        # Verify exact voxel match to make_sphere_mask_brain
        mk_ref = sc.make_sphere_mask_brain(grid, c30, 30.0)
        assert bstats["n_brain"] == int(mk_ref.sum()), "Voxel count mismatch!"

        v1_ref = sc.extract_all_protocols(b_d1[gn]["U1"], {p: protos[p] for p in prots_g})
        v2_ref = sc.extract_all_protocols(b_d1[gn]["U2"], {p: protos[p] for p in prots_g})
        born_report["models"][gn] = {
            "build_time_s": round(dt_b, 3),
            "n_brain_vox": bm.n_brain,
            "n_brain_faces": bm.n_faces,
            "center_sphere_stats": bstats,
            "checks": {},
        }

        for cid in lsc.TARGET_PATHS:
            c = cases[cid]
            g1_i = sc.admittivity(c.sigma_f1, c.eps_r_f1, diel["f1_hz"], diel["eps0"])
            g2_i = sc.admittivity(c.sigma_f2, c.eps_r_f2, diel["f2_hz"], diel["eps0"])
            dv1_lin, dv2_lin = bm.predict_lin_adjoint(b_idx, g1_i, g2_i)
            dv1_brn, dv2_brn = bm.predict_face_born(b_idx, g1_i, g2_i)

            for p in prots_g:
                if gn == "G2a":
                    v1_nl = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U1"], {p: protos[p]})[p]
                    v2_nl = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U2"], {p: protos[p]})[p]
                else:
                    v1_nl = ctr_store[f"G2b_D1_30ctr_{cid}_v1_opp8"]
                    v2_nl = ctr_store[f"G2b_D1_30ctr_{cid}_v2_opp8"]

                ddv_nl = sc.calibrate_ci_complex(v1_nl, v2_nl, v1_ref[p], v2_ref[p])["ddv_fd_c"]
                ddv_lin = sc.calibrate_ci_complex(v1_ref[p] + dv1_lin[p], v2_ref[p] + dv2_lin[p], v1_ref[p], v2_ref[p])["ddv_fd_c"]
                ddv_brn = sc.calibrate_ci_complex(v1_ref[p] + dv1_brn[p], v2_ref[p] + dv2_brn[p], v1_ref[p], v2_ref[p])["ddv_fd_c"]

                def _cmp(pred, ref):
                    pr, rr = sc.to_real(pred), sc.to_real(ref)
                    n_p, n_r = float(np.linalg.norm(pr)), float(np.linalg.norm(rr))
                    cos = float(np.dot(pr, rr) / max(n_p * n_r, 1e-30))
                    rel = float(np.linalg.norm(pr - rr) / max(n_r, 1e-30))
                    # Also post-P_perp comparison
                    Qp_ = projs_ext[gn][p]["hard"]["J_pos_plus_zprop"]
                    pp, rp = sc.proj_perp_vec_real(Qp_, pred), sc.proj_perp_vec_real(Qp_, ref)
                    cos_p = float(np.dot(pp, rp) / max(np.linalg.norm(pp) * np.linalg.norm(rp), 1e-30))
                    rel_p = float(np.linalg.norm(pp - rp) / max(np.linalg.norm(rp), 1e-30))
                    return {
                        "cos_sim_raw": cos,
                        "rel_diff_raw": rel,
                        "mag_ratio_pred_over_nl": n_p / max(n_r, 1e-30),
                        "cos_sim_pperp": cos_p,
                        "rel_diff_pperp": rel_p,
                    }

                c_lin_fd = _cmp(ddv_lin, ddv_nl)
                c_brn_fd = _cmp(ddv_brn, ddv_nl)
                c_lin_td = _cmp(dv2_lin[p], v2_nl - v2_ref[p])
                c_brn_td = _cmp(dv2_brn[p], v2_nl - v2_ref[p])

                born_report["models"][gn]["checks"][f"{p}__{cid}"] = {
                    "S_lin_fdC": c_lin_fd,
                    "face_born_fdC": c_brn_fd,
                    "S_lin_td100": c_lin_td,
                    "face_born_td100": c_brn_td,
                }
                log(
                    f"  [{gn} {p:13s} {cid[:16]:16s}] "
                    f"S_lin fdC: cos={c_lin_fd['cos_sim_raw']:+.4f} rel={c_lin_fd['rel_diff_raw']:.3f} mag={c_lin_fd['mag_ratio_pred_over_nl']:.3f}x | "
                    f"faceBorn fdC: cos={c_brn_fd['cos_sim_raw']:+.4f} rel={c_brn_fd['rel_diff_raw']:.3f} mag={c_brn_fd['mag_ratio_pred_over_nl']:.3f}x"
                )
        del bm

    # 5. Timing probe on fresh warm solves (to compute exact wall-time budget!)
    log("\n--- TIMING PROBE (FRESH WARM SOLVES + CACHE INVENTORY) ---")
    th_a, zs_a, _ = sc.make_geom_coords("G2a")
    th_b, zs_b, _ = sc.make_geom_coords("G2b")
    patches_a0, _ = sc.build_smooth_electrodes(grid, th_a, zs_a, 5.0, 5.0, diel["a_elec_m2"])
    patches_b0, _ = sc.build_smooth_electrodes(grid, th_b, zs_b, 5.0, 5.0, diel["a_elec_m2"])
    # Warm up Numba JIT
    try:
        sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, gam1_d1, patches_a0, diel["z_yang_10k"]), grid.n_act, 16, omega=lsc.OMEGA, maxiter=2)
    except Exception:
        pass

    # Probe 1: fresh G2a tang025_d3 on D1_matched (also check draw #0 parity against cache!)
    pj_a0, _ = sc.build_smooth_electrodes(grid, th_a + np.deg2rad(0.25) * draws_t[0], zs_a, 5.0, 5.0, diel["a_elec_m2"])
    # Only run draw #0 sanity on 10kHz? Fast ~10s, worth 100% RNG verification
    U1_chk, _, st_chk = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam1_d1, pj_a0, diel["z_yang_10k"]), grid.n_act, x0=b_d1["G2a"]["X1"])
    d0_rel = float(np.linalg.norm(U1_chk - pert_store["G2a_D1_matched_tang025_d0_U1"]) / np.linalg.norm(pert_store["G2a_D1_matched_tang025_d0_U1"]))
    log(f"  Cached draw #0 RNG check (G2a D1 tang025_d0 f1): rel_diff={d0_rel:.3e} (time={st_chk['solve_time_s']:.2f}s, it={st_chk['max_iters']})")
    assert d0_rel < 1e-8, f"Cached RNG draw mismatch: {d0_rel}"

    # Probe 2: G2a tang025_d3 (f1+f2)
    pj_a3, _ = sc.build_smooth_electrodes(grid, th_a + np.deg2rad(0.25) * draws_t[3], zs_a, 5.0, 5.0, diel["a_elec_m2"])
    _, _, sa1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam1_d1, pj_a3, diel["z_yang_10k"]), grid.n_act, x0=b_d1["G2a"]["X1"])
    _, _, sa2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, gam2_d1, pj_a3, diel["z_yang_100k"]), grid.n_act, x0=b_d1["G2a"]["X2"])
    t_g2a_pair = sa1["solve_time_s"] + sa2["solve_time_s"]
    log(f"  WARM G2a 2x8 pair (f1+f2): {t_g2a_pair:.2f}s (it={sa1['max_iters']}/{sa2['max_iters']})")

    # Probe 3: G2b dipole tang025_d3 (f1+f2)
    pj_b3, _ = sc.build_smooth_electrodes(grid, th_b + np.deg2rad(0.25) * draws_t[3], zs_b, 5.0, 5.0, diel["a_elec_m2"])
    _, _, sb1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, gam1_d1, pj_b3, diel["z_yang_10k"]), grid.n_act, b_d1["G2b"]["X8_1"], p_opp_obj)
    _, _, sb2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, gam2_d1, pj_b3, diel["z_yang_100k"]), grid.n_act, b_d1["G2b"]["X8_2"], p_opp_obj)
    t_g2b_pair = sb1["solve_time_s"] + sb2["solve_time_s"]
    log(f"  WARM G2b dip8 pair (f1+f2): {t_g2b_pair:.2f}s (it={sb1['max_iters']}/{sb2['max_iters']})")

    # Count exact missing Exp A pairs across core 5 conds (n=5) and optional scalp_0.7x/1.4x (n=5)
    core5 = ["D1_matched", "D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm"]
    scalp2 = ["scalp_0.7x", "scalp_1.4x"]

    def _count_missing(conds_l):
        na, nb = 0, 0
        for cond in conds_l:
            for di in range(5):
                for pfx in ("tang025", "ax05"):
                    if f"G2a_{cond}_{pfx}_d{di}_U1" not in pert_store:
                        na += 1
                    if f"G2b_{cond}_{pfx}_d{di}_v1_opp8" not in pert_store:
                        nb += 1
        return na, nb

    na_c5, nb_c5 = _count_missing(core5)
    na_s2, nb_s2 = _count_missing(scalp2)
    est_expA_c5 = (na_c5 * t_g2a_pair + nb_c5 * t_g2b_pair) / 60.0
    est_expA_s2 = (na_s2 * t_g2a_pair + nb_s2 * t_g2b_pair) / 60.0

    # Exp B nonlinear test pairs: test_ID=48 (G2a + G2b = 48+48), test_OOD=24 (G2a + G2b = 24+24)
    est_expB_full = (72 * t_g2a_pair + 72 * t_g2b_pair) / 60.0
    est_expB_trim32 = ((32 + 24) * t_g2a_pair + (32 + 24) * t_g2b_pair) / 60.0

    log(f"\n--- WALL-TIME PROJECTION (target < 28 min) ---")
    log(f"  Missing Exp A core5 (n=5): G2a={na_c5} pairs, G2b={nb_c5} pairs -> est {est_expA_c5:.1f} min")
    log(f"  Missing Exp A scalp2 (n=5): G2a={na_s2} pairs, G2b={nb_s2} pairs -> est {est_expA_s2:.1f} min")
    log(f"  Exp B FULL (test_ID=48 + test_OOD=24, both G2a+G2b): 72+72 pairs -> est {est_expB_full:.1f} min")
    log(f"  Exp B TRIM (test_ID=32 + test_OOD=24, both G2a+G2b): 56+56 pairs -> est {est_expB_trim32:.1f} min")
    log(f"  Total core5 + ExpB_full = {est_expA_c5 + est_expB_full:.1f} min")
    log(f"  Total core5+scalp2 + ExpB_full = {est_expA_c5 + est_expA_s2 + est_expB_full:.1f} min")
    log(f"  Total core5 + ExpB_trim32 = {est_expA_c5 + est_expB_trim32:.1f} min")

    born_report["timing_probe"] = {
        "t_g2a_pair_s": round(t_g2a_pair, 3),
        "t_g2b_pair_s": round(t_g2b_pair, 3),
        "missing_expA_core5": {"G2a": na_c5, "G2b": nb_c5, "est_min": round(est_expA_c5, 2)},
        "missing_expA_scalp2": {"G2a": na_s2, "G2b": nb_s2, "est_min": round(est_expA_s2, 2)},
        "est_expB_full_min": round(est_expB_full, 2),
        "est_expB_trim32_min": round(est_expB_trim32, 2),
        "est_total_core5_full_min": round(est_expA_c5 + est_expB_full, 2),
        "est_total_all7_full_min": round(est_expA_c5 + est_expA_s2 + est_expB_full, 2),
        "est_total_core5_trim32_min": round(est_expA_c5 + est_expB_trim32, 2),
        "d0_rng_rel_diff": d0_rel,
    }
    born_report["parity_all_pass"] = True
    born_report["caveat"] = "Single 49 y male MRI (Zenodo 3888381, odc-by, 4.0 mm FVM); +Y/-Y chirality UNVERIFIED. S_lin is first-order Taylor in conductivity; face_born uses exact harmonic face conductance delta (still unperturbed background fields)."

    (lsc.RES_DIR / "expB_born_vs_nonlinear_check.json").write_text(json.dumps(born_report, indent=2))
    (lsc.LOG_DIR / "step0_plan.txt").write_text("\n".join(lines) + "\n")
    log(f"\nSTEP 0 DONE in {time.perf_counter()-t0:.1f}s | RSS={sc.get_rss_mb():.1f} MiB")


if __name__ == "__main__":
    main()
