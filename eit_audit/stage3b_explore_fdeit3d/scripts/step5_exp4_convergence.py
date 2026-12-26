#!/usr/bin/env python3
"""Step 5 — Exp 4: Bounded Voxel Convergence (4.0 mm vs 3.0 mm, and 2.5 mm ONLY if RAM/time safe).

Evaluates G1 skip5_d6 (Setting D1, Yang 2017 z_l(omega)) on:
  - tumor_10mm_center (glioblastoma_disp)
  - tumor_20mm_center (glioblastoma_disp)
  - hemorrhage_clotted_10mm_center (hemorrhage_clotted)
  - hemorrhage_clotted_20mm_center (hemorrhage_clotted)
  - tumor_20mm_front (glioblastoma_disp)
Reports raw & volume-normalized ddv_fd_c_pct, phase deg, voxel count, vol/vol_nom, and % delta vs 4.0 mm.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
CACHE_DIR = Path("/content/EIT-Project/eit_audit/stage1c_ext/downloads/3888381")

sys.path.insert(0, str(SCRIPT_DIR))
from fvm3d_complex import (  # noqa: E402
    MSH_PATH,
    PRIOR_STEP2_JSON,
    Z_BELT_MM,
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

OMEGA = 1.55
RTOL = 1e-10


def mem_avail_gb():
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / (1024 ** 2)
    return 0.0


def run_resolution(spacing_mm, diel, s2, nodes_xyz, tet_nodes, tet_phys_tag, cases, protos):
    avail = mem_avail_gb()
    est_vox = 60222.0 * ((4.0 / spacing_mm) ** 3)
    # Conservative peak RAM estimate: ~12 KB per active voxel (CSR + X_sol + Numba buffers + temps)
    est_gb = est_vox * 12e3 / (1024 ** 3)
    print(f"\n=== EXP 4: {spacing_mm:.1f} mm | MemAvail={avail:.2f} GiB | est_vox={est_vox:,.0f} | est_RAM={est_gb:.2f} GiB ===", flush=True)
    if est_gb > 0.65 * avail:
        print(f"  SKIPPING {spacing_mm:.1f} mm: est_RAM exceeds 65% of MemAvail!", flush=True)
        return None, f"SKIPPED_RAM_GUARD (est={est_gb:.2f} GiB > 65% of {avail:.2f} GiB)"

    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]
    vol, xs, ys, zs, iz_belt = voxelize_msh(nodes_xyz, tet_nodes, tet_phys_tag, spacing_mm=spacing_mm)
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy)
    th = np.arange(16) * (2.0 * np.pi / 16.0)
    patches, ginfo = build_smooth_electrodes(grid, th, np.full(16, Z_BELT_MM), 5.0, 5.0, diel["a_elec_m2"])
    print(f"  Grid: n_act={grid.n_act:,}, faces/el={ginfo['n_faces_min_max']}, max_face_frac={ginfo['max_total_face_frac']}, RSS={get_rss_mb():.1f} MB", flush=True)

    gam1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)
    A1 = assemble_fvm_cem_complex(grid, gam1, patches, diel["z_yang_10k"])
    try:
        solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, maxiter=2)
    except Exception:
        pass
    U1_b, X1_b, st1 = solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, rtol=RTOL, maxiter=3000)
    print(f"  Baseline f1: {st1['solve_time_s']:.2f}s, max_it={st1['max_iters']}, res={st1['max_rel_res']:.2e}, rec={st1['recip_err']:.2e}", flush=True)
    if spacing_mm < 3.0 and st1["solve_time_s"] > 45.0:
        print(f"  ABORTING {spacing_mm:.1f} mm perturbation sweep: baseline solve {st1['solve_time_s']:.1f}s > 45s cap!", flush=True)
        return None, f"SKIPPED_TIME_CAP (baseline_f1={st1['solve_time_s']:.1f}s > 45s)"

    A2 = assemble_fvm_cem_complex(grid, gam2, patches, diel["z_yang_100k"])
    U2_b, X2_b, st2 = solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL, maxiter=3000)
    print(f"  Baseline f2: {st2['solve_time_s']:.2f}s, max_it={st2['max_iters']}, RSS={get_rss_mb():.1f} MB", flush=True)
    v1_b = extract_all_protocols(U1_b, protos)["skip5_d6"]
    v2_b = extract_all_protocols(U2_b, protos)["skip5_d6"]

    rows = []
    for cname, pname, diam_mm, cxyz in cases:
        mask = make_sphere_mask_brain(grid, cxyz, float(diam_mm))
        n_vox = int(mask.sum())
        vol_3d = n_vox * (spacing_mm ** 3)
        vol_nom = (4.0 / 3.0) * np.pi * (0.5 * diam_mm) ** 3
        vol_ratio = vol_3d / vol_nom
        (s1, e1), (s2v, e2v) = diel["pathologies"][pname]
        g1 = gam1.copy(); g1[mask] = admittivity(s1, e1, f1, eps0)
        g2 = gam2.copy(); g2[mask] = admittivity(s2v, e2v, f2, eps0)
        A1i = assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"])
        U1i, _, si1 = solve_ssor_cocg_fast(A1i, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL, maxiter=3000)
        A2i = assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"])
        U2i, _, si2 = solve_ssor_cocg_fast(A2i, grid.n_act, 16, omega=OMEGA, x0_mat=X2_b, rtol=RTOL, maxiter=3000)
        v1i = extract_all_protocols(U1i, protos)["skip5_d6"]
        v2i = extract_all_protocols(U2i, protos)["skip5_d6"]
        m = compute_fd_metrics(v1_b, v2_b, v1i, v2i)
        rows.append({
            "spacing_mm": spacing_mm,
            "n_act_voxels": grid.n_act,
            "case": cname,
            "pathology": pname,
            "diam_mm": diam_mm,
            "n_vox_lesion": n_vox,
            "vol_3d_mm3": round(vol_3d, 1),
            "vol_nom_mm3": round(vol_nom, 1),
            "vol_ratio": vol_ratio,
            "td_10k_pct": m["td_10k_pct"],
            "td_100k_pct": m["td_100k_pct"],
            "fdC_sub_pct": m["fdC_sub_pct"],
            "fdC_volnorm_pct": m["fdC_sub_pct"] / vol_ratio,
            "phase_deg": m["phase_deg"],
            "snr_0db_dB": m["snr_0db_dB"],
            "solve_s_total": round(si1["solve_time_s"] + si2["solve_time_s"], 2),
        })
        print(f"  {cname:30s}: vox={n_vox:3d} ({vol_ratio:.2f}x) | fdC={m['fdC_sub_pct']:.5f}% (norm={m['fdC_sub_pct']/vol_ratio:.5f}%) | ph={m['phase_deg']:+.1f}° | {si1['solve_time_s']+si2['solve_time_s']:.1f}s", flush=True)
    return rows, "OK"


def main():
    t0 = time.perf_counter()
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    locs2 = s2["inclusion_placements"]
    protos = build_protocols(["skip5_d6"])

    c_ctr10 = locs2["10mm"]["center"]["center_mm"] + [56.0]
    c_ctr20 = locs2["20mm"]["center"]["center_mm"] + [56.0]
    c_frt20 = locs2["20mm"]["front"]["center_mm"] + [56.0]
    cases = [
        ("tumor_10mm_center",              "glioblastoma_disp",  10, c_ctr10),
        ("tumor_20mm_center",              "glioblastoma_disp",  20, c_ctr20),
        ("hemorrhage_clotted_10mm_center", "hemorrhage_clotted", 10, c_ctr10),
        ("hemorrhage_clotted_20mm_center", "hemorrhage_clotted", 20, c_ctr20),
        ("tumor_20mm_front",               "glioblastoma_disp",  20, c_frt20),
    ]

    # Reuse exact 4.0 mm results from exp1_3d_fdeit_matrix.csv for instant consistency!
    df1 = pd.read_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv")
    all_rows = []
    for cname, pname, diam, _ in cases:
        loc = "front" if "front" in cname else "center"
        m = df1[(df1["setting"] == "D1") & (df1["z_mode"] == "yang_z") & (df1["diam_mm"] == diam) & (df1["location"] == loc) & (df1["pathology"] == pname) & (df1["protocol"] == "skip5_d6")].iloc[0]
        all_rows.append({
            "spacing_mm": 4.0,
            "n_act_voxels": 60222,
            "case": cname,
            "pathology": pname,
            "diam_mm": diam,
            "n_vox_lesion": int(m["n_vox"]),
            "vol_3d_mm3": float(m["vol_3d_mm3"]),
            "vol_nom_mm3": float(m["vol_nom_mm3"]),
            "vol_ratio": float(m["vol_ratio"]),
            "td_10k_pct": float(m["td_10k_pct"]),
            "td_100k_pct": float(m["td_100k_pct"]),
            "fdC_sub_pct": float(m["fdC_sub_pct"]),
            "fdC_volnorm_pct": float(m["fdC_volnorm_pct"]),
            "phase_deg": float(m["phase_deg"]),
            "snr_0db_dB": float(m["snr_0db_dB"]),
            "solve_s_total": 0.0,
        })

    # Parse Gmsh once for 3.0 mm (and conditional 2.5 mm)
    _, _, _, nodes_xyz, tet_nodes, tet_phys_tag = parse_gmsh_msh(str(MSH_PATH))

    statuses = {"4.0mm": "OK_REUSED_EXP1"}
    rows_3, st_3 = run_resolution(3.0, diel, s2, nodes_xyz, tet_nodes, tet_phys_tag, cases, protos)
    statuses["3.0mm"] = st_3
    if rows_3:
        all_rows.extend(rows_3)

    # Conditional 2.5 mm only if 3.0 mm finished fast and RAM allows
    if rows_3 and max(r["solve_s_total"] for r in rows_3) < 40.0 and mem_avail_gb() > 4.5:
        rows_25, st_25 = run_resolution(2.5, diel, s2, nodes_xyz, tet_nodes, tet_phys_tag, cases[:4], protos)
        statuses["2.5mm"] = st_25
        if rows_25:
            all_rows.extend(rows_25)
    else:
        statuses["2.5mm"] = "SKIPPED_TIME_OR_RAM_GUARD"
        print("  SKIPPING 2.5 mm (time/RAM guard based on 3.0 mm solve time).", flush=True)

    df = pd.DataFrame(all_rows)
    # Add % delta vs 4.0 mm
    base4 = df[df["spacing_mm"] == 4.0].set_index("case")
    df["delta_raw_vs_4mm_pct"] = [100.0 * (r["fdC_sub_pct"] - base4.loc[r["case"], "fdC_sub_pct"]) / base4.loc[r["case"], "fdC_sub_pct"] for _, r in df.iterrows()]
    df["delta_volnorm_vs_4mm_pct"] = [100.0 * (r["fdC_volnorm_pct"] - base4.loc[r["case"], "fdC_volnorm_pct"]) / base4.loc[r["case"], "fdC_volnorm_pct"] for _, r in df.iterrows()]
    df.to_csv(RES_DIR / "exp4_voxel_convergence.csv", index=False)
    (RES_DIR / "exp4_status.json").write_text(json.dumps({"statuses": statuses, "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2))
    print(f"\nEXP 4 DONE in {time.perf_counter()-t0:.1f}s | statuses={statuses}", flush=True)


if __name__ == "__main__":
    main()
