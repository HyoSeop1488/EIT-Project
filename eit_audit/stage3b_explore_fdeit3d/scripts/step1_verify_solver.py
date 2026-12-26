#!/usr/bin/env python3
"""Step 1: Voxelize 3888381 (4.0 mm), inspect axial anatomy for G1/G2a/G2b,
benchmark complex-symmetric 3D FVM-CEM solvers, verify all invariants,
cross-check Stage 3B-Explore-3D real parity, and verify smooth-patch jitter linearity."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
LOG_PATH = OUT_DIR / "logs" / "step1_solver_verify.txt"
CACHE_DIR = Path("/content/EIT-Project/eit_audit/stage1c_ext/downloads/3888381")

sys.path.insert(0, str(SCRIPT_DIR))
from fvm3d_complex import (  # noqa: E402
    MSH_PATH,
    PRIOR_STEP2_JSON,
    PRIOR_STEP3_JSON,
    Z_BELT_MM,
    admittivity,
    assemble_fvm_cem_complex,
    build_discrete_belt_patches_parity,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    check_symmetry,
    extract_all_protocols,
    get_rss_mb,
    load_dielectric_config,
    make_bg_gamma_active,
    make_sphere_mask_brain,
    parse_gmsh_msh,
    solve_all_electrodes,
    voxelize_msh,
)


def main():
    t0 = time.perf_counter()
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    s3 = json.loads(PRIOR_STEP3_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)

    log("=== STEP 1: 3D COMPLEX FVM-CEM SOLVER VERIFICATION ===")
    log(f"Loaded dielectric config schema: {diel['provenance']['schema_version']}")
    log(f"eps0 = {diel['eps0']:.10e} F/m | f1 = {diel['f1_hz']:.0f} Hz | f2 = {diel['f2_hz']:.0f} Hz")
    log(f"Yang 2017 areal z_l: 10kHz={diel['z_yang_10k']} Ohm*m^2 | 100kHz={diel['z_yang_100k']} Ohm*m^2 | A_elec={diel['a_elec_m2']*1e4:.1f} cm^2")
    log("\nLoaded 10/100 kHz tissues (Setting D1 / D2 spongiosa):")
    for k, v in diel["bg_d1"].items():
        log(f"  label={k}: f1=({v[0][0]:.6f} S/m, eps={v[0][1]:.2f}) | f2=({v[1][0]:.6f} S/m, eps={v[1][1]:.2f})")
    sp_d2 = diel["bg_d2"][3]
    log(f"  label=3 (D2 bone_cancellous): f1=({sp_d2[0][0]:.6f}, eps={sp_d2[0][1]:.2f}) | f2=({sp_d2[1][0]:.6f}, eps={sp_d2[1][1]:.2f})")
    log("Pathologies loaded:")
    for name, v in diel["pathologies"].items():
        log(f"  {name:22s}: f1=({v[0][0]:.6f}, eps={v[0][1]:.2f}) | f2=({v[1][0]:.6f}, eps={v[1][1]:.2f})")
    log("Provenance tags:")
    for k, v in diel["provenance"].items():
        log(f"  {k}: {v}")

    # Voxelize 4.0 mm (cache inside gitignored downloads/3888381/)
    c4_path = CACHE_DIR / "_cache_vox4mm.npz"
    if c4_path.exists():
        d = np.load(c4_path)
        vol, xs, ys, zs, iz_belt = d["vol"], d["xs"], d["ys"], d["zs"], int(d["iz_belt"])
        log(f"\nLoaded cached 4.0 mm grid: shape={vol.shape}, active={(vol>0).sum():,}, iz_belt={iz_belt} (z={zs[iz_belt]:.1f} mm)")
    else:
        _, _, _, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(str(MSH_PATH))
        vol, xs, ys, zs, iz_belt = voxelize_msh(nodes_xyz, tet_nodes, tet_phys_tag, spacing_mm=4.0)
        np.savez_compressed(c4_path, vol=vol, xs=xs, ys=ys, zs=zs, iz_belt=np.int32(iz_belt))
        del nodes_xyz, tet_nodes, tet_phys_tag

    # Check axial anatomy for continuous closed scalp loop & brain presence (z = 28..88 mm)
    log("\nAxial slice scan (4.0 mm) for G1/G2a/G2b ring viability:")
    for iz, zv in enumerate(zs):
        if 24.0 <= zv <= 88.0:
            sl = vol[:, :, iz]
            head = sl > 0
            filled = binary_fill_holes(head)
            n_holes = int((filled & ~head).sum())
            scalp_n = int((sl == 1).sum())
            brain_n = int((sl >= 5).sum())
            ixs, iys = np.where(head)
            dx = float(xs[ixs.max()] - xs[ixs.min()] + 4.0) if len(ixs) else 0.0
            dy = float(ys[iys.max()] - ys[iys.min()] + 4.0) if len(iys) else 0.0
            log(f"  z={zv:5.1f} mm | holes={n_holes:2d} | dx={dx:5.1f} dy={dy:5.1f} mm | scalp_vox={scalp_n:3d} | brain_vox={brain_n:3d}")

    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy, z_band_mm=(16.0, 100.0))
    log(f"\nFVM3DGrid built: n_act={grid.n_act:,}, interior_faces={len(grid.pair_i0):,}, bnd_faces={len(grid.bnd_ci):,}, RSS={get_rss_mb():.1f} MB")

    # Smooth G1 electrodes (16 el at z=56 mm, sigma=5.0 mm -> FWHM=11.77 mm, A=1.0 cm^2)
    thetas_g1 = np.arange(16) * (2.0 * np.pi / 16.0)
    zs_g1 = np.full(16, Z_BELT_MM)
    patches_g1, info_g1 = build_smooth_electrodes(grid, thetas_g1, zs_g1, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=diel["a_elec_m2"])
    log(f"\nSmooth G1 electrodes: FWHM_t={info_g1['fwhm_t_mm']} mm, FWHM_z={info_g1['fwhm_z_mm']} mm, "
        f"A={info_g1['a_elec_cm2']} cm^2, faces/el={info_g1['n_faces_min_max']}, "
        f"max_single_face_frac={info_g1['max_single_face_frac']}, max_total_face_frac={info_g1['max_total_face_frac']}")

    # Assemble real (eps_r = 0) and complex 100 kHz matrices
    gam_real_100k = np.array([0.0] + [diel["bg_d1"][k][1][0] for k in range(1, 7)], dtype=np.float64)[grid.act_labels]
    gam_cplx_zero_er = gam_real_100k.astype(np.complex128)
    gam_cplx_100k = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, diel["f2_hz"], diel["eps0"])

    A_real = assemble_fvm_cem_complex(grid, gam_real_100k, patches_g1, float(diel["z_yang_100k"].real), dtype=np.float64)
    A_zero = assemble_fvm_cem_complex(grid, gam_cplx_zero_er, patches_g1, complex(diel["z_yang_100k"].real, 0.0), dtype=np.complex128)
    A_cplx = assemble_fvm_cem_complex(grid, gam_cplx_100k, patches_g1, diel["z_yang_100k"], dtype=np.complex128)

    sym_err = check_symmetry(A_cplx)
    log(f"\nMatrix A_cplx: shape={A_cplx.shape}, nnz={A_cplx.nnz:,}, symmetry_err={sym_err:.3e}")
    assert sym_err < 1e-14, f"Matrix not complex-symmetric: {sym_err}"

    # Verify imag_leak == 0 and real_parity vs float64 solver
    U_real, _, st_real = solve_all_electrodes(A_real, grid.n_act, 16, method="ssor_cocg", omega=1.3, rtol=1e-11, maxiter=2000)
    U_zero, _, st_zero = solve_all_electrodes(A_zero, grid.n_act, 16, method="ssor_cocg", omega=1.3, rtol=1e-11, maxiter=2000)
    imag_leak = float(np.max(np.abs(U_zero.imag)))
    real_parity = float(np.max(np.abs(U_zero.real - U_real)) / np.max(np.abs(U_real)))
    log(f"\nReal baseline (ssor_cocg w=1.3): t={st_real['solve_time_s']:.2f}s, max_it={st_real['max_iters']}, res={st_real['max_rel_res']:.2e}, "
        f"recip={st_real['recip_err']:.2e}, gauge={st_real['gauge_err']:.2e}, cons={st_real['conservation_err']:.2e}")
    log(f"eps_r=0 checks: imag_leak={imag_leak:.3e} (<1e-13), real_parity={real_parity:.3e} (<=1e-10)")
    assert imag_leak < 1e-13, f"imag_leak failed: {imag_leak}"
    assert real_parity <= 1e-10, f"real_parity failed: {real_parity}"

    # Benchmark complex 100 kHz solvers
    log("\n=== COMPLEX 100 kHz SOLVER BENCHMARK (16 currents, rtol=1e-10, COLD START) ===")
    log(f"{'method':20s} | {'time_s':>6s} | {'tot_it':>6s} | {'max_it':>6s} | {'rel_res':>9s} | {'recip':>9s} | {'gauge':>9s} | {'cons':>9s} | {'vs_ref':>9s} | {'RSS_MB':>6s}")
    U_ref = None
    bench = []
    configs = [
        ("jacobi_cocg", 1.0),
        ("ssor_cocg", 1.2),
        ("ssor_cocg", 1.4),
        ("ssor_cocg", 1.55),
        ("jacobi_bicgstab", 1.0),
        ("ssor_bicgstab", 1.3),
        ("jacobi_gmres", 1.0),
    ]
    for method, omega in configs:
        label = f"{method}(w={omega:.2f})" if "ssor" in method else method
        try:
            # Warmup jit for ssor_cocg already happened on A_zero
            U_c, X_c, st = solve_all_electrodes(A_cplx, grid.n_act, 16, method=method, omega=omega, rtol=1e-10, maxiter=2500, timeout_s=45.0)
            if U_ref is None:
                U_ref = U_c
                diff = 0.0
            else:
                diff = float(np.max(np.abs(U_c - U_ref)) / np.max(np.abs(U_ref)))
            rss = get_rss_mb()
            log(f"{label:20s} | {st['solve_time_s']:6.2f} | {st['tot_iters']:6d} | {st['max_iters']:6d} | "
                f"{st['max_rel_res']:9.2e} | {st['recip_err']:9.2e} | {st['gauge_err']:9.2e} | {st['conservation_err']:9.2e} | {diff:9.2e} | {rss:6.1f}")
            bench.append({"label": label, "method": method, "omega": omega, "rss_mb": round(rss, 1), "vs_ref": diff, **st})
        except Exception as e:
            log(f"{label:20s} | FAILED: {e}")
            bench.append({"label": label, "method": method, "omega": omega, "error": str(e)})

    # Pick fastest passing solver
    passing = [b for b in bench if "error" not in b and b["max_rel_res"] <= 1e-10 and b["recip_err"] <= 1e-8 and b["gauge_err"] <= 1e-8 and b["conservation_err"] <= 1e-8]
    best = min(passing, key=lambda b: b["solve_time_s"])
    log(f"\nBEST VERIFIED SOLVER: {best['label']} ({best['solve_time_s']:.2f}s cold, {best['max_iters']} max iters)")

    # Cross-check Setting A real parity vs stage3b_explore_3d (tumor_20mm_center, skip5_d6, discrete belt)
    log("\n=== CROSS-CHECK: REAL tdEIT PARITY vs STAGE 3B-EXPLORE-3D (Setting A, discrete belt) ===")
    sigma_a = {1: 0.33, 2: 0.010, 3: 0.010, 4: 1.79, 5: 0.107, 6: 0.107}
    z_idx_disc = list(range(iz_belt - 1, iz_belt + 3))
    patches_disc = build_discrete_belt_patches_parity(grid, z_idx_disc, L=16, elec_half_deg=5.0)
    g_a_base = np.array([0.0] + [sigma_a[k] for k in range(1, 7)], dtype=np.float64)[grid.act_labels]
    A_pa_base = assemble_fvm_cem_complex(grid, g_a_base, patches_disc, 0.01, dtype=np.float64)
    U_pa_base, X_pa_base, st_pa = solve_all_electrodes(A_pa_base, grid.n_act, 16, method="ssor_cocg", omega=1.4, rtol=1e-10)

    c_t20 = s2["inclusion_placements"]["20mm"]["center"]["center_mm"] + [Z_BELT_MM]
    m_t20 = make_sphere_mask_brain(grid, c_t20, 20.0)
    g_a_t20 = g_a_base.copy()
    g_a_t20[m_t20] = 0.375
    A_pa_t20 = assemble_fvm_cem_complex(grid, g_a_t20, patches_disc, 0.01, dtype=np.float64)
    U_pa_t20, _, st_pa2 = solve_all_electrodes(A_pa_t20, grid.n_act, 16, method="ssor_cocg", omega=1.4, x0_mat=X_pa_base, rtol=1e-10)
    protos = build_protocols(["adj_d1", "skip5_d6", "opp_unique_d8"])
    vb = extract_all_protocols(U_pa_base, protos)
    vt = extract_all_protocols(U_pa_t20, protos)
    for pn in ("adj_d1", "skip5_d6", "opp_unique_d8"):
        ours = 100.0 * float(np.linalg.norm(vt[pn] - vb[pn]) / np.linalg.norm(vb[pn]))
        pk = "opp_unique" if pn == "opp_unique_d8" else pn
        prior = s3["cases"]["tumor_20mm_center"]["protocols"][pk]["rel_3d_fvm_pct"]
        log(f"  {pn:14s}: ours={ours:.5f}% vs prior_3d={prior:.5f}% (rel_diff={abs(ours-prior)/prior:.3e})")
    log(f"  t20_vox={int(m_t20.sum())} (prior={s3['cases']['tumor_20mm_center']['n_vox_3d']}) | warm solve={st_pa2['solve_time_s']:.2f}s ({st_pa2['max_iters']} iters)")

    # Quick smooth-patch jitter linearity guard (zero noise, 100 kHz complex, Yang z_l)
    log("\n=== SMOOTH-PATCH JITTER LINEARITY GUARD (zero noise, 100 kHz, Yang z_l) ===")
    U_base_c, X_base_c, _ = solve_all_electrodes(A_cplx, grid.n_act, 16, method=best["method"], omega=best["omega"], rtol=1e-11)
    v_base_c = extract_all_protocols(U_base_c, build_protocols(["skip5_d6"]))["skip5_d6"]
    n_base_c = float(np.linalg.norm(v_base_c))
    # Tangential +delta on all electrodes alternately (+,-,+,-) to test true relative displacement!
    signs = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(16)])
    t_shifts = {}
    for deg in (0.25, 0.50, 1.00):
        th_j = thetas_g1 + np.deg2rad(deg) * signs
        pj, _ = build_smooth_electrodes(grid, th_j, zs_g1, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=diel["a_elec_m2"])
        Aj = assemble_fvm_cem_complex(grid, gam_cplx_100k, pj, diel["z_yang_100k"], dtype=np.complex128)
        Uj, _, _ = solve_all_electrodes(Aj, grid.n_act, 16, method=best["method"], omega=best["omega"], x0_mat=X_base_c, rtol=1e-11)
        vj = extract_all_protocols(Uj, build_protocols(["skip5_d6"]))["skip5_d6"]
        t_shifts[deg] = 100.0 * float(np.linalg.norm(vj - v_base_c) / n_base_c)
    tr1 = t_shifts[0.50] / t_shifts[0.25]
    tr2 = t_shifts[1.00] / t_shifts[0.50]
    log(f"  Tangential: 0.25°={t_shifts[0.25]:.5f}%, 0.50°={t_shifts[0.50]:.5f}% (ratio={tr1:.3f}), 1.00°={t_shifts[1.00]:.5f}% (ratio={tr2:.3f})")

    z_shifts = {}
    for dz in (0.5, 1.0, 2.0):
        zj = zs_g1 + dz * signs
        pj, _ = build_smooth_electrodes(grid, thetas_g1, zj, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=diel["a_elec_m2"])
        Aj = assemble_fvm_cem_complex(grid, gam_cplx_100k, pj, diel["z_yang_100k"], dtype=np.complex128)
        Uj, _, _ = solve_all_electrodes(Aj, grid.n_act, 16, method=best["method"], omega=best["omega"], x0_mat=X_base_c, rtol=1e-11)
        vj = extract_all_protocols(Uj, build_protocols(["skip5_d6"]))["skip5_d6"]
        z_shifts[dz] = 100.0 * float(np.linalg.norm(vj - v_base_c) / n_base_c)
    zr1 = z_shifts[1.0] / z_shifts[0.5]
    zr2 = z_shifts[2.0] / z_shifts[1.0]
    log(f"  Axial:      0.5mm={z_shifts[0.5]:.5f}%, 1.0mm={z_shifts[1.0]:.5f}% (ratio={zr1:.3f}), 2.0mm={z_shifts[2.0]:.5f}% (ratio={zr2:.3f})")
    assert 1.7 <= tr1 <= 2.3 and 1.7 <= zr1 <= 2.3, f"Linearity guard failed: tr1={tr1}, zr1={zr1}"
    log("  LINEARITY GUARD: PASS (both tangential and axial within [1.7, 2.3]!)")

    # Save structured summary JSON alongside text log
    summary = {
        "best_solver": best,
        "benchmarks": bench,
        "real_parity_check": {
            "imag_leak": imag_leak,
            "real_parity": real_parity,
            "symmetry_err": sym_err,
        },
        "smooth_g1_info": info_g1,
        "linearity_guard": {
            "tangential_pct": t_shifts,
            "tangential_ratio_050_025": tr1,
            "tangential_ratio_100_050": tr2,
            "axial_pct": z_shifts,
            "axial_ratio_10_05": zr1,
            "axial_ratio_20_10": zr2,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    LOG_PATH.write_text("\n".join(lines) + "\n")
    (OUT_DIR / "results" / "step1_solver_bench.json").write_text(json.dumps(summary, indent=2))
    log(f"\nSaved {LOG_PATH} | elapsed={summary['elapsed_s']}s")


if __name__ == "__main__":
    main()
