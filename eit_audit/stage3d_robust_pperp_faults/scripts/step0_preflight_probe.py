#!/usr/bin/env python3
"""Step 0 — Preflight, Parity Anchor, Dynamic Channel Mask Check & Timing Probe."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3d_common as s3d  # noqa: E402

sc = s3d.sc
lsc = s3d.lsc


def main():
    t0 = time.perf_counter()
    s3d.ensure_dirs()
    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log("=== STAGE 3D-ROBUST-PPERP-FAULTS — STEP 0 PREFLIGHT & TIMING PROBE ===")
    log(f"SEED={s3d.SEED} | OMEGA={s3d.OMEGA} | RTOL={s3d.RTOL} (fallback {s3d.RTOL_FALLBACK})")
    log(f"RSS start: {sc.get_rss_mb():.1f} MiB")

    # 1. Mesh MD5
    assert sc.MSH_PATH.exists(), f"Missing mesh: {sc.MSH_PATH}"
    got_md5 = sc.md5_file(sc.MSH_PATH)
    assert got_md5 == sc.EXPECTED_MD5, f"MD5 mismatch: {got_md5} != {sc.EXPECTED_MD5}"
    log(f"Mesh MD5 OK: {sc.MSH_PATH.name} ({got_md5})")

    # 2. Grid, diel, cases, protocols
    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, lit_meta = sc.load_target_cases()
    protos = sc.build_protocols(s3d.PROTS)
    log(f"Grid: n_act={grid.n_act:,}, faces={len(grid.pair_i0):,}, belt_center_xy={s2['belt_center_mm']}")

    # 3. Dynamic e0 surviving channel check from src/protocols.py
    log("\n--- DYNAMIC SURVIVING CHANNEL COUNTS (e0 removed, src/protocols.py) ---")
    for p in s3d.PROTS:
        m = s3d.touching_mask_from_src(protos, p, bad_el=0)
        log(f"  {p:14s}: surviving={int(m.sum())}/{len(m)} (dropped={int((~m).sum())})")
        if p == "opp_unique_d8":
            assert int(m.sum()) == 72 and len(m) == 96
        if p == "skip5_d6":
            assert int(m.sum()) == 144 and len(m) == 192

    # 4. Prior caches
    base_store = s3d.load_cache_dict(s3d.PRIOR_BASE_CACHE)
    pert_store = s3d.load_cache_dict(s3d.PRIOR_PERT_CACHE)
    extra_pert = s3d.load_cache_dict(s3d.PRIOR_EXTRA_PERT_CACHE)
    ctr_store = s3d.load_cache_dict(s3d.PRIOR_CTR_CACHE)
    test_store = s3d.load_cache_dict(s3d.PRIOR_TEST_CACHE)
    log(f"\nPrior caches: baselines={len(base_store)}, perts={len(pert_store)}, extra_perts={len(extra_pert)}, "
        f"ctr30={len(ctr_store)}, expB_tests={len(test_store)}")

    # 5. Parity anchors + Jacobian build timing
    log("\n--- PARITY ANCHORS & JACOBIAN BUILD TIMING ---")
    b_d1 = s3d.load_base_dict(base_store, grid, diel, "D1_matched", "G2a")
    tj = time.perf_counter()
    projs_ext, sv_info = lsc.build_d1_projectors_extended(grid, diel, protos, "G2a", b_d1, prots=s3d.PROTS)
    dt_jac = time.perf_counter() - tj
    log(f"D1 Jacobian+SVD build (both opp8 & skip5): {dt_jac:.2f}s")
    for p in s3d.PROTS:
        si = sv_info[p]
        log(f"  {p:14s}: real_dim={si['real_dim']}, cond_pz={si['cond_pz']:.2f}, s_max={si['s_max']:.5f}, "
            f"E16={si['cum_energy_r16']:.4f}, E32={si['cum_energy_r32']:.4f}")

    v1_a = sc.extract_all_protocols(b_d1["U1"], protos)["opp_unique_d8"]
    v2_a = sc.extract_all_protocols(b_d1["U2"], protos)["opp_unique_d8"]
    n2_a = float(np.linalg.norm(v2_a))
    cid_hem = "hem_clot_yang16_cd_wmscaled"
    v1_h = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid_hem}_U1"], protos)["opp_unique_d8"]
    v2_h = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid_hem}_U2"], protos)["opp_unique_d8"]
    fdm_h = sc.compute_fd_metrics(v1_a, v2_a, v1_h, v2_h)
    Qp = projs_ext["opp_unique_d8"]["hard"]["J_pos_plus_zprop"]
    nl_vals = []
    for di in range(3):
        v1j = sc.extract_all_protocols(pert_store[f"G2a_D1_matched_tang025_d{di}_U1"], protos)["opp_unique_d8"]
        v2j = sc.extract_all_protocols(pert_store[f"G2a_D1_matched_tang025_d{di}_U2"], protos)["opp_unique_d8"]
        ddvj = sc.calibrate_ci_complex(v1j, v2j, v1_a, v2_a)["ddv_fd_c"]
        nl_vals.append(100.0 * sc.proj_perp_norm_real(Qp, ddvj) / n2_a)
    nl_med = float(np.median(nl_vals))

    ref_fdc = sc.PARITY_ANCHORS["G2a_opp8_30ctr_hem_wmscaled_fdC_pct"]
    ref_nl = sc.PARITY_ANCHORS["G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct"]
    for name, got, ref in [
        ("G2a_opp8_30ctr_hem_wmscaled_fdC_pct", fdm_h["fdC_sub_pct"], ref_fdc),
        ("G2a_opp8_D1_nl_tang_025_J_pos_plus_zprop_fdC_pct", nl_med, ref_nl),
    ]:
        rel = 100.0 * abs(got - ref) / max(abs(ref), 1e-15)
        assert rel <= 0.5, f"PARITY FAIL {name}: got={got} ref={ref} rel={rel:.4f}%"
        log(f"  [PASS] {name:50s}: got={got:.8f} ref={ref:.8f} (rel={rel:.5f}%)")

    # 6. Timing probe: 1 cold D1 f1 solve, 1 warm perturbed f1+f2 pair, 1 faulty 1000x f1+f2 pair
    log("\n--- TIMING PROBE (COLD D1, WARM PERT, FAULTY 1000x) ---")
    th0, zs0, _ = sc.make_geom_coords("G2a")
    patches0, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
    # Cold D1 f1 solve (also warms up numba/C kernel)
    A_d1_1 = sc.assemble_fvm_cem_complex(grid, b_d1["gam1"], patches0, b_d1["z1"])
    U_cold, _, st_cold = sc.solve_checked(A_d1_1, grid.n_act, x0=None, omega=s3d.OMEGA, rtol=s3d.RTOL, maxiter=3500)
    cold_rel = float(np.max(np.abs(U_cold - b_d1["U1"])) / np.max(np.abs(b_d1["U1"])))
    log(f"  COLD D1 f1 solve: {st_cold['solve_time_s']:.2f}s (max_it={st_cold['max_iters']}, res={st_cold['max_rel_res']:.2e}, rel_diff_vs_cache={cold_rel:.2e})")

    # Warm perturbed draw d0 (verify speed & exactness vs cache)
    draws_t, _ = sc.get_rng_draws(s3d.SEED)
    dth0 = np.deg2rad(0.25) * draws_t[0]
    patches_p, _ = sc.build_smooth_electrodes(grid, th0 + dth0, zs0, 5.0, 5.0, diel["a_elec_m2"])
    tr = s3d.make_solver_tracker()
    U1p, _, U2p, _, sp1, sp2 = s3d.solve_f1_f2_pair(
        grid, b_d1["gam1"], b_d1["gam2"], patches_p, b_d1["z1"], b_d1["z2"],
        b_d1["X1"], b_d1["X2"], tr,
    )
    tp_pair = sp1["solve_time_s"] + sp2["solve_time_s"]
    p_rel = float(np.max(np.abs(U1p - pert_store["G2a_D1_matched_tang025_d0_U1"])) / np.max(np.abs(b_d1["U1"])))
    log(f"  WARM pert f1+f2 pair: {tp_pair:.2f}s (f1={sp1['solve_time_s']:.2f}s/{sp1['max_iters']}it, "
        f"f2={sp2['solve_time_s']:.2f}s/{sp2['max_iters']}it, rel_diff_vs_cache={p_rel:.2e})")

    # Faulty detached 1000x on e0 (also cache it so Step 2 reuses it for free!)
    z1_det = np.full(16, b_d1["z1"], dtype=np.complex128); z1_det[0] = 1000.0 * b_d1["z1"]
    z2_det = np.full(16, b_d1["z2"], dtype=np.complex128); z2_det[0] = 1000.0 * b_d1["z2"]
    U1f, _, U2f, _, sf1, sf2 = s3d.solve_f1_f2_pair(
        grid, b_d1["gam1"], b_d1["gam2"], patches0, z1_det, z2_det,
        b_d1["X1"], b_d1["X2"], tr, maxiter=4000,
    )
    tf_pair = sf1["solve_time_s"] + sf2["solve_time_s"]
    log(f"  FAULTY 1000x e0 f1+f2 pair: {tf_pair:.2f}s (f1={sf1['solve_time_s']:.2f}s/{sf1['max_iters']}it/res={sf1['max_rel_res']:.2e}, "
        f"f2={sf2['solve_time_s']:.2f}s/{sf2['max_iters']}it/res={sf2['max_rel_res']:.2e})")

    # Cache the probe detached 1000x solve so we don't recompute it!
    new_cache = s3d.load_cache_dict(s3d.NEW_CACHE)
    new_cache["G2a_D1_fault_detached_1000x_U1"] = U1f
    new_cache["G2a_D1_fault_detached_1000x_U2"] = U2f
    s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)

    # 7. Check which scalp extra draws are missing & build solve plan
    missing_scalp = 0
    for cond in ("scalp_0.7x", "scalp_1.4x"):
        for pfx in ("tang025", "ax05"):
            for di in range(5):
                k1 = f"G2a_{cond}_{pfx}_d{di}_U1"
                if k1 not in pert_store and k1 not in extra_pert:
                    missing_scalp += 1

    # Count exact planned pairs
    n_expA_ens = 4       # skull_0.6x, skull_1.7x, ring_z_minus4mm, ring_z_plus2mm (baselines w/ X)
    n_expA_midp = 3      # 1 mid_periph r~40mm x 3 pathologies
    n_expB_pairs = 8     # (sweat0.5x w/ X + 1el_5x w/ X) x 4 conds (D1, D2, skull_0.5x, ring_z+4mm)
    n_expC_faults = 3    # highZ_100x, disp_tang_2deg, disp_ax_3mm (1000x ALREADY CACHED!)
    n_expC_belt = 3      # global belt shift +1.5, +3.0, -3.0 deg
    n_expC_les_shift = 0 # Note: can test belt angle on U_ref AND shifted fdC!
    n_core = n_expA_ens + n_expA_midp + n_expB_pairs + n_expC_faults + n_expC_belt
    n_with_scalp = n_core + missing_scalp

    est_pair_s = max(tp_pair, tf_pair) * 0.5 + tp_pair * 0.5
    # Assembly + bookkeeping overhead ~2.5s/pair
    est_core_min = n_core * (est_pair_s + 2.5) / 60.0 + 1.5
    est_full_min = n_with_scalp * (est_pair_s + 2.5) / 60.0 + 1.5

    log("\n--- SOLVE COUNT & WALL-TIME PROJECTION (budget < 28 min) ---")
    log(f"  Exp A ensemble baselines (skull_0.6x, skull_1.7x, z-4mm, z+2mm): {n_expA_ens} pairs")
    log(f"  Exp A mid_periph (r~40mm, 3 pathologies): {n_expA_midp} pairs")
    log(f"  Exp A missing scalp_0.7x/1.4x (d1..d4): {missing_scalp} pairs")
    log(f"  Exp B (sweat0.5x + 1el_5x w/ X across 4 conds): {n_expB_pairs} pairs")
    log(f"  Exp C single-el faults remaining (100x, 2deg, 3mm; 1000x cached): {n_expC_faults} pairs")
    log(f"  Exp C global belt shifts (+1.5, +3.0, -3.0 deg): {n_expC_belt} pairs")
    log(f"  Exp D (additive drift & K=8 ramp, reuses cached test_ID/test_OOD): 0 pairs")
    log(f"  CORE total (no scalp d1..d4): {n_core} pairs -> est {est_core_min:.1f} min")
    log(f"  FULL total (incl. scalp d1..d4): {n_with_scalp} pairs -> est {est_full_min:.1f} min")
    include_scalp = est_full_min <= 26.0
    log(f"  PLAN DECISION: include_scalp_d1_4={include_scalp} (threshold=26.0 min)")
    log(f"RSS end: {sc.get_rss_mb():.1f} MiB | Step 0 wall: {time.perf_counter()-t0:.1f}s")

    plan_path = s3d.LOG_DIR / "step0_plan.txt"
    plan_path.write_text("\n".join(lines) + "\n")
    (s3d.RES_DIR / "step0_probe_meta.json").write_text(json.dumps({
        "cold_d1_f1_s": st_cold["solve_time_s"],
        "warm_pert_pair_s": tp_pair,
        "fault_1000x_pair_s": tf_pair,
        "dt_jac_build_s": dt_jac,
        "missing_scalp_pairs": missing_scalp,
        "n_core_pairs": n_core,
        "n_full_pairs": n_with_scalp,
        "est_core_min": round(est_core_min, 2),
        "est_full_min": round(est_full_min, 2),
        "include_scalp_d1_4": include_scalp,
        "parity_fdC_pct": fdm_h["fdC_sub_pct"],
        "parity_nl_tang025_pct": nl_med,
        "e0_surviving_opp8": 72,
        "e0_surviving_skip5": 144,
    }, indent=2))
    print(f"Saved {plan_path}", flush=True)


if __name__ == "__main__":
    main()
