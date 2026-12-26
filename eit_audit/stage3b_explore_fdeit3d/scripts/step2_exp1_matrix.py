#!/usr/bin/env python3
"""Step 2 — Exp 1: Full 3D fdEIT Matrix (10/100 kHz complex, WWU DUNEuro 3888381, 4.0 mm FVM).

Primary: Setting D1 (scalp=muscle proxy, spongiosa=compact_skull) + Yang 2017 z_l(omega).
Sensitivity: Setting D2 (spongiosa=bone_cancellous) background dispersion & wrong-skull mismatch,
plus flat_z (0.01 Ohm*m^2) cross-check on 20mm_center vs stage3b_explore_fdeit (2D slice).
Saves:
  results/exp1_3d_fdeit_matrix.csv
  results/exp1_bg_dispersion_check.csv
  results/exp1_baselines_g1.npz  (inside downloads/3888381/, NOT OUT_DIR, for reuse by Exp 2/3!)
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
    PRIOR_FDEIT_CSV,
    PRIOR_STEP2_JSON,
    PROT_NAMES,
    Z_BELT_MM,
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    compute_fd_metrics,
    extract_all_protocols,
    load_dielectric_config,
    make_bg_gamma_active,
    make_sphere_mask_brain,
    solve_ssor_cocg_fast,
)
from src.features import align_alpha_complex, calibrate_ci_complex  # noqa: E402

OMEGA = 1.55
RTOL = 1e-10


def main():
    t0 = time.perf_counter()
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    locs2 = s2["inclusion_placements"]
    f1, f2 = diel["f1_hz"], diel["f2_hz"]
    eps0 = diel["eps0"]

    d4 = np.load(CACHE_DIR / "_cache_vox4mm.npz")
    grid = build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    thetas_g1 = np.arange(16) * (2.0 * np.pi / 16.0)
    zs_g1 = np.full(16, Z_BELT_MM)
    patches_g1, info_g1 = build_smooth_electrodes(
        grid, thetas_g1, zs_g1, sigma_t_mm=5.0, sigma_z_mm=5.0, a_elec_m2=diel["a_elec_m2"]
    )
    protos = build_protocols(PROT_NAMES)

    # Load 2D reference table (stage3b_explore_fdeit, thin_fine, flat_z)
    df2d = pd.read_csv(PRIOR_FDEIT_CSV)
    df2d_thin = df2d[df2d["head"] == "thin"].copy()

    def ref2d_val(diam_mm, loc_name, path_name, proto_name):
        # Match stage3b_explore_fdeit closest geometry (10mm_mid/20mm_mid vs shallow) & protocol
        geom_key = f"{diam_mm}mm_mid" if loc_name in ("center", "z+16mm", "z+32mm") else f"{diam_mm}mm_shallow"
        if diam_mm == 30:
            return float("nan"), "NA_no_2d_30mm"
        if proto_name not in ("skip5_d6", "hybrid_full"):
            return float("nan"), "NA_proto"
        m = df2d_thin[(df2d_thin["geometry"] == geom_key) & (df2d_thin["pathology"] == path_name) & (df2d_thin["protocol"] == proto_name)]
        if len(m) == 0:
            return float("nan"), "NA"
        return float(m["ddv_fd_c_pct"].iloc[0]), geom_key

    # Baselines: D1 (yang_z), D2 (yang_z), D1 (flat_z)
    gam_d1_f1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam_d1_f2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)
    gam_d2_f1 = make_bg_gamma_active(grid.act_labels, diel["bg_d2"], 0, f1, eps0)
    gam_d2_f2 = make_bg_gamma_active(grid.act_labels, diel["bg_d2"], 1, f2, eps0)

    print("=== EXP 1: BASELINES ===", flush=True)
    A_d1_1 = assemble_fvm_cem_complex(grid, gam_d1_f1, patches_g1, diel["z_yang_10k"])
    # JIT warmup
    try:
        solve_ssor_cocg_fast(A_d1_1, grid.n_act, 16, omega=OMEGA, maxiter=2)
    except Exception:
        pass
    U_d1_1, X_d1_1, st = solve_ssor_cocg_fast(A_d1_1, grid.n_act, 16, omega=OMEGA, rtol=RTOL)
    print(f"  D1 f1 (yang_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}, res={st['max_rel_res']:.2e}, rec={st['recip_err']:.2e}", flush=True)

    A_d1_2 = assemble_fvm_cem_complex(grid, gam_d1_f2, patches_g1, diel["z_yang_100k"])
    U_d1_2, X_d1_2, st = solve_ssor_cocg_fast(A_d1_2, grid.n_act, 16, omega=OMEGA, x0_mat=X_d1_1, rtol=RTOL)
    print(f"  D1 f2 (yang_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}, res={st['max_rel_res']:.2e}, rec={st['recip_err']:.2e}", flush=True)

    A_d2_1 = assemble_fvm_cem_complex(grid, gam_d2_f1, patches_g1, diel["z_yang_10k"])
    U_d2_1, X_d2_1, st = solve_ssor_cocg_fast(A_d2_1, grid.n_act, 16, omega=OMEGA, x0_mat=X_d1_1, rtol=RTOL)
    print(f"  D2 f1 (yang_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}, res={st['max_rel_res']:.2e}", flush=True)

    A_d2_2 = assemble_fvm_cem_complex(grid, gam_d2_f2, patches_g1, diel["z_yang_100k"])
    U_d2_2, X_d2_2, st = solve_ssor_cocg_fast(A_d2_2, grid.n_act, 16, omega=OMEGA, x0_mat=X_d1_2, rtol=RTOL)
    print(f"  D2 f2 (yang_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}, res={st['max_rel_res']:.2e}", flush=True)

    A_f_1 = assemble_fvm_cem_complex(grid, gam_d1_f1, patches_g1, diel["z_flat"])
    U_f_1, X_f_1, st = solve_ssor_cocg_fast(A_f_1, grid.n_act, 16, omega=OMEGA, x0_mat=X_d1_1, rtol=RTOL)
    print(f"  D1 f1 (flat_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}", flush=True)

    A_f_2 = assemble_fvm_cem_complex(grid, gam_d1_f2, patches_g1, diel["z_flat"])
    U_f_2, X_f_2, st = solve_ssor_cocg_fast(A_f_2, grid.n_act, 16, omega=OMEGA, x0_mat=X_d1_2, rtol=RTOL)
    print(f"  D1 f2 (flat_z): {st['solve_time_s']:.2f}s, it={st['max_iters']}", flush=True)

    # Save baselines in gitignored downloads dir for instant reuse in Exp 2 / Exp 3!
    np.savez(
        CACHE_DIR / "_cache_g1_baselines.npz",
        U_d1_1=U_d1_1, X_d1_1=X_d1_1, U_d1_2=U_d1_2, X_d1_2=X_d1_2,
        U_d2_1=U_d2_1, U_d2_2=U_d2_2,
        U_f_1=U_f_1, X_f_1=X_f_1, U_f_2=U_f_2, X_f_2=X_f_2,
    )

    v_d1_1 = extract_all_protocols(U_d1_1, protos)
    v_d1_2 = extract_all_protocols(U_d1_2, protos)
    v_d2_1 = extract_all_protocols(U_d2_1, protos)
    v_d2_2 = extract_all_protocols(U_d2_2, protos)
    v_f_1 = extract_all_protocols(U_f_1, protos)
    v_f_2 = extract_all_protocols(U_f_2, protos)

    # Background dispersion & D2-vs-D1 wrong-skull mismatch check
    bg_rows = []
    for pn in PROT_NAMES:
        for tag, v1, v2 in [("D1_yang_z", v_d1_1[pn], v_d1_2[pn]), ("D2_yang_z", v_d2_1[pn], v_d2_2[pn]), ("D1_flat_z", v_f_1[pn], v_f_2[pn])]:
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            raw_disp_pct = 100.0 * float(np.linalg.norm(v2 - v1)) / n1
            res_w, ac = align_alpha_complex(v2, v1, normalize=True)
            bg_rows.append({
                "check": f"{tag}_healthy_dispersion",
                "protocol": pn,
                "raw_diff_pct": raw_disp_pct,
                "alpha_c_abs": float(abs(ac)),
                "alpha_c_deg": float(np.degrees(np.angle(ac))),
                "fdW_bg_res_pct": 100.0 * float(np.linalg.norm(res_w)),
                "fdC_mismatch_pct": 0.0,
                "td10_mismatch_pct": 0.0,
                "td100_mismatch_pct": 0.0,
            })
        # Wrong-skull/spongiosa ref mismatch: D2 healthy calibrated with D1 c_i!
        cal_mm = calibrate_ci_complex(v_d2_1[pn], v_d2_2[pn], v_d1_1[pn], v_d1_2[pn])
        mm_fdc = 100.0 * float(np.linalg.norm(cal_mm["ddv_fd_c"])) / float(np.linalg.norm(v_d1_2[pn]))
        mm_td10 = 100.0 * float(np.linalg.norm(v_d2_1[pn] - v_d1_1[pn])) / float(np.linalg.norm(v_d1_1[pn]))
        mm_td100 = 100.0 * float(np.linalg.norm(v_d2_2[pn] - v_d1_2[pn])) / float(np.linalg.norm(v_d1_2[pn]))
        bg_rows.append({
            "check": "D2_vs_D1_wrong_spongiosa_ref",
            "protocol": pn,
            "raw_diff_pct": float("nan"),
            "alpha_c_abs": float("nan"),
            "alpha_c_deg": float("nan"),
            "fdW_bg_res_pct": float("nan"),
            "fdC_mismatch_pct": mm_fdc,
            "td10_mismatch_pct": mm_td10,
            "td100_mismatch_pct": mm_td100,
        })
    pd.DataFrame(bg_rows).to_csv(RES_DIR / "exp1_bg_dispersion_check.csv", index=False)
    print("\n=== BACKGROUND DISPERSION & D2-vs-D1 MISMATCH (skip5_d6) ===", flush=True)
    for r in bg_rows:
        if r["protocol"] == "skip5_d6":
            print(f"  {r['check']:30s}: disp={r['raw_diff_pct']:.3f}% fdW_bg={r['fdW_bg_res_pct']:.3f}% "
                  f"mm_fdC={r['fdC_mismatch_pct']:.4f}% mm_td10={r['td10_mismatch_pct']:.3f}% mm_td100={r['td100_mismatch_pct']:.3f}%", flush=True)

    # Lesion matrix
    # Full 6 pathologies on core 6 locations; key 3 (GBM_disp, edema, hem_clotted) on remaining 6
    all_paths = list(diel["pathologies"].keys())
    key_paths = ["glioblastoma_disp", "vasogenic_edema", "hemorrhage_clotted"]

    locations = [
        (20, "center",    locs2["20mm"]["center"]["center_mm"] + [56.0],   all_paths),
        (20, "front",     locs2["20mm"]["front"]["center_mm"] + [56.0],    all_paths),
        (20, "left_Y+",   locs2["20mm"]["left_Y+"]["center_mm"] + [56.0],  all_paths),
        (10, "center",    locs2["10mm"]["center"]["center_mm"] + [56.0],   all_paths),
        (30, "center",    locs2["20mm"]["center"]["center_mm"] + [56.0],   all_paths),
        (30, "front",     locs2["20mm"]["front"]["center_mm"] + [56.0],    all_paths),
        (20, "back",      locs2["20mm"]["back"]["center_mm"] + [56.0],     key_paths),
        (20, "right_Y-",  locs2["20mm"]["right_Y-"]["center_mm"] + [56.0], key_paths),
        (20, "z+16mm",    locs2["20mm"]["center"]["center_mm"] + [72.0],   key_paths),
        (20, "z+32mm",    locs2["20mm"]["center"]["center_mm"] + [88.0],   key_paths),
        (10, "front",     locs2["10mm"]["front"]["center_mm"] + [56.0],    key_paths),
        (10, "left_Y+",   locs2["10mm"]["left_Y+"]["center_mm"] + [56.0],  key_paths),
    ]

    rows = []
    solve_count = 0

    def _run_case(setting_tag, z_mode, diam_mm, loc_name, cxyz, path_list, g1_bg, g2_bg, x1_b, x2_b, v1_b, v2_b, z1, z2):
        nonlocal solve_count
        mask = make_sphere_mask_brain(grid, cxyz, float(diam_mm))
        n_vox = int(mask.sum())
        vol_3d = n_vox * (grid.spacing_mm ** 3)
        vol_nom = (4.0 / 3.0) * np.pi * (0.5 * diam_mm) ** 3
        vol_ratio = vol_3d / vol_nom
        # Cache (freq_idx, sigma, eps_r) to avoid duplicate f2 solves (GBM_disp == GBM_flat_sig @ 100k!)
        cache = {}
        for pname in path_list:
            (s1, e1), (s2v, e2v) = diel["pathologies"][pname]
            k1 = (0, round(s1, 9), round(e1, 6))
            k2 = (1, round(s2v, 9), round(e2v, 6))
            if k1 not in cache:
                g1 = g1_bg.copy()
                g1[mask] = admittivity(s1, e1, f1, eps0)
                A1 = assemble_fvm_cem_complex(grid, g1, patches_g1, z1)
                U1, _, _ = solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, x0_mat=x1_b, rtol=RTOL)
                cache[k1] = extract_all_protocols(U1, protos)
                solve_count += 1
            if k2 not in cache:
                g2 = g2_bg.copy()
                g2[mask] = admittivity(s2v, e2v, f2, eps0)
                A2 = assemble_fvm_cem_complex(grid, g2, patches_g1, z2)
                U2, _, _ = solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=OMEGA, x0_mat=x2_b, rtol=RTOL)
                cache[k2] = extract_all_protocols(U2, protos)
                solve_count += 1

            v1l = cache[k1]
            v2l = cache[k2]
            for pr in PROT_NAMES:
                m = compute_fd_metrics(v1_b[pr], v2_b[pr], v1l[pr], v2l[pr])
                r2d, g2d = ref2d_val(diam_mm, loc_name, pname, pr)
                ratio_3d_2d = (r2d / m["fdC_sub_pct"]) if (np.isfinite(r2d) and m["fdC_sub_pct"] > 0) else float("nan")
                fd_norm_pct = m["fdC_sub_pct"] / vol_ratio
                snr_0_norm = -20.0 * np.log10(max(fd_norm_pct / 100.0, 1e-15))
                rows.append({
                    "setting": setting_tag,
                    "z_mode": z_mode,
                    "diam_mm": diam_mm,
                    "location": loc_name,
                    "pathology": pname,
                    "protocol": pr,
                    "n_vox": n_vox,
                    "vol_3d_mm3": round(vol_3d, 1),
                    "vol_nom_mm3": round(vol_nom, 1),
                    "vol_ratio": vol_ratio,
                    "td_10k_pct": m["td_10k_pct"],
                    "td_100k_pct": m["td_100k_pct"],
                    "fdW_sub_pct": m["fdW_sub_pct"],
                    "fdC_sub_pct": m["fdC_sub_pct"],
                    "fdC_volnorm_pct": fd_norm_pct,
                    "amp_ratio": m["amp_ratio"],
                    "phase_deg": m["phase_deg"],
                    "ref_2d_fdC_pct": r2d,
                    "ref_2d_geom": g2d,
                    "atten_2d_over_3d": ratio_3d_2d,
                    "snr_0db_dB": m["snr_0db_dB"],
                    "snr_10db_dB": m["snr_10db_dB"],
                    "snr_0db_volnorm_dB": snr_0_norm,
                    "snr_K16_equiv_0db": m["snr_0db_dB"] - 10.0 * np.log10(16.0),
                    "snr_K64_equiv_0db": m["snr_0db_dB"] - 10.0 * np.log10(64.0),
                    "snr_K256_equiv_0db": m["snr_0db_dB"] - 10.0 * np.log10(256.0),
                })

    print(f"\n=== EXP 1: RUNNING 12 LOCATIONS (D1 yang_z) ===", flush=True)
    for diam_mm, loc_name, cxyz, plist in locations:
        tl = time.perf_counter()
        _run_case("D1", "yang_z", diam_mm, loc_name, cxyz, plist, gam_d1_f1, gam_d1_f2, X_d1_1, X_d1_2, v_d1_1, v_d1_2, diel["z_yang_10k"], diel["z_yang_100k"])
        # Flush CSV incrementally
        pd.DataFrame(rows).to_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv", index=False)
        # Print skip5 summary for this location
        sub = [r for r in rows if r["setting"] == "D1" and r["z_mode"] == "yang_z" and r["diam_mm"] == diam_mm and r["location"] == loc_name and r["protocol"] == "skip5_d6"]
        print(f"  [{diam_mm}mm {loc_name:9s}] {time.perf_counter()-tl:5.1f}s (solves={solve_count}) | " +
              " | ".join(f"{r['pathology'][:7]}:{r['fdC_sub_pct']:.4f}%({r['snr_0db_dB']:.1f}dB, {r['phase_deg']:+.1f}°)" for r in sub[:3]), flush=True)

    # D2 spongiosa sensitivity & D1 flat_z cross-check on 20mm_center
    print("\n=== EXP 1: D2 SPONGIOSA & D1 FLAT_Z CROSS-CHECKS (20mm_center) ===", flush=True)
    c20 = locs2["20mm"]["center"]["center_mm"] + [56.0]
    _run_case("D2", "yang_z", 20, "center", c20, ["glioblastoma_disp", "hemorrhage_clotted"],
              gam_d2_f1, gam_d2_f2, X_d2_1, X_d2_2, v_d2_1, v_d2_2, diel["z_yang_10k"], diel["z_yang_100k"])
    _run_case("D1", "flat_z", 20, "center", c20, ["glioblastoma_disp", "hemorrhage_clotted"],
              gam_d1_f1, gam_d1_f2, X_f_1, X_f_2, v_f_1, v_f_2, diel["z_flat"], diel["z_flat"])

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv", index=False)
    for stg, zm in [("D2", "yang_z"), ("D1", "flat_z")]:
        sub = df[(df["setting"] == stg) & (df["z_mode"] == zm) & (df["protocol"] == "skip5_d6")]
        for _, r in sub.iterrows():
            print(f"  {stg}_{zm} {r['pathology']:20s}: fdC={r['fdC_sub_pct']:.4f}% ({r['snr_0db_dB']:.1f} dB, {r['phase_deg']:+.1f}°)", flush=True)

    dt = time.perf_counter() - t0
    print(f"\nEXP 1 DONE: {len(df)} rows, {solve_count} perturbation solves, wall={dt:.1f}s ({dt/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
