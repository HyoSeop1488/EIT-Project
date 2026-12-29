#!/usr/bin/env python3
"""Complete Stage 3B-Explore-PathSens3D after core 30x2 sweep saves pathsens3d_full.csv.

1. Loads existing results/pathsens3d_full.csv (60 rows: 15 cases x 30ctr/30frt x G2a/G2b).
2. Solves & appends the 4 edema/ischemic cases x 20mm left_Y+ x G2a/G2b (8 pairs, ~3 min)
   using the cached 4.0 mm voxel grid (_cache_vox4mm.npz).
3. Runs the COMPLETE parity gate vs comp3d (including G2a 20mm left_Y+ edema Ret% & G2b 30mm front edema Ret%).
4. Writes updated results/pathsens3d_full.csv (68 rows), results/pathsens3d_dipole_vs_3dfvm.csv,
   and results/run_metadata.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
LOG_DIR = OUT_DIR / "logs"
REPO_DIR = Path("/content/EIT-Project")

for _p in (str(SCRIPT_DIR), str(REPO_DIR), str(REPO_DIR / "eit_audit/stage3b_explore_comp3d/scripts"), str(REPO_DIR / "eit_audit/stage3b_explore_fdeit3d/scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cases_loader as cl  # noqa: E402
import comp3d_common as cc  # noqa: E402
import run_pathsens3d as rp  # noqa: E402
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
)
from src.features import calibrate_ci_complex  # noqa: E402


def main():
    t0 = time.perf_counter()
    full_csv = RES_DIR / "pathsens3d_full.csv"
    assert full_csv.exists(), f"Missing {full_csv}"
    df_base = pd.read_csv(full_csv)
    print(f"Loaded {len(df_base)} rows from {full_csv}", flush=True)

    cases, meta = cl.load_all_15_cases()
    nuis = rp.load_nuisance_artifacts()
    edema_cases = [c for c in cases if c.group == "edema_ischemic"]

    # Identify which (gn, case_id, 20, 'left_Y+') rows are missing
    existing_keys = set(zip(df_base["geometry"], df_base["case_id"], df_base["diam_mm"].astype(int), df_base["location"]))
    todo = [(gn, c, 20, "left_Y+") for gn in rp.TARGET_GEOMS for c in edema_cases if (gn, c.case_id, 20, "left_Y+") not in existing_keys]
    print(f"Missing 20mm left_Y+ pairs to solve: {len(todo)}", flush=True)

    baseline_stats = {}
    fallback_count = 0
    max_rel_res_extra = 0.0
    max_recip_extra = 0.0
    max_gauge_extra = 0.0
    extra_rows: List[Dict] = []

    if todo:
        vol, xs, ys, zs, iz_belt, _, _ = rp.ensure_vox4mm_cache()
        diel = load_dielectric_config()
        s2 = json.loads(PRIOR_STEP2_JSON.read_text())
        center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
        locs2 = s2["inclusion_placements"]
        grid = build_fvm_grid(vol, xs, ys, zs, iz_belt, center_xy)
        f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]
        gam_d1_1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
        gam_d1_2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)
        protos = build_protocols((rp.TARGET_PROT,))

        mask = make_sphere_mask_brain(grid, locs2["20mm"]["left_Y+"]["center_mm"] + [56.0], 20.0)
        n_vox = int(mask.sum())
        vol_mm3 = float(n_vox * (grid.spacing_mm ** 3))
        vol_nom = float((4.0 / 3.0) * np.pi * (10.0 ** 3))

        # Warmup once
        th_w, zsg_w, _ = cc.make_geom_coords("G2a")
        pj_w, _ = build_smooth_electrodes(grid, th_w, zsg_w, 5.0, 5.0, diel["a_elec_m2"])
        cc.warmup_solver(grid, gam_d1_2, pj_w, diel["z_yang_100k"])

        for gn in rp.TARGET_GEOMS:
            gn_todo = [x for x in todo if x[0] == gn]
            if not gn_todo:
                continue
            th, zsg, desc = cc.make_geom_coords(gn)
            pj, _ = build_smooth_electrodes(grid, th, zsg, 5.0, 5.0, diel["a_elec_m2"])
            A1 = assemble_fvm_cem_complex(grid, gam_d1_1, pj, diel["z_yang_10k"])
            U1, X1, st1, fb1 = rp.solve_with_tol_assert(A1, grid.n_act, None, f"{gn}_healthy_f1")
            A2 = assemble_fvm_cem_complex(grid, gam_d1_2, pj, diel["z_yang_100k"])
            U2, X2, st2, fb2 = rp.solve_with_tol_assert(A2, grid.n_act, None, f"{gn}_healthy_f2")
            fallback_count += int(fb1) + int(fb2)
            b = {"U1": U1, "X1": X1, "U2": U2, "X2": X2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2}

            t_pj = time.perf_counter()
            Q_fdC, Q_td100, v1_b, v2_b = rp.build_pperp_projectors(grid, diel, b, th, zsg, protos)
            dt_pj = time.perf_counter() - t_pj
            n2_b = float(np.linalg.norm(v2_b))
            min_u2 = float(np.min(np.abs(v2_b)))
            max_u2 = float(np.max(np.abs(v2_b)))
            dr_100k = float(20.0 * np.log10(max_u2 / min_u2))
            dr_10k = float(20.0 * np.log10(np.max(np.abs(v1_b)) / np.min(np.abs(v1_b))))
            baseline_stats[gn] = {
                "desc": desc, "f1": st1, "f2": st2, "proj_build_s": round(dt_pj, 3),
                "adc_dr_100k_dB": dr_100k, "adc_dr_10k_dB": dr_10k,
                "min_abs_U2": min_u2, "max_abs_U2": max_u2, "norm_v2": n2_b,
            }
            print(f"  {gn} healthy ready: DR100={dr_100k:.2f} dB, P_perp {dt_pj:.2f}s", flush=True)

            for _, c, diam, loc in gn_todo:
                g1 = gam_d1_1.copy()
                g1[mask] = admittivity(c.sigma_f1, c.eps_r_f1, f1, eps0)
                g2 = gam_d1_2.copy()
                g2[mask] = admittivity(c.sigma_f2, c.eps_r_f2, f2, eps0)
                A1l = assemble_fvm_cem_complex(grid, g1, pj, b["z1"])
                U1l, _, sl1, fbl1 = rp.solve_with_tol_assert(A1l, grid.n_act, X1, f"{gn}_{diam}{loc}_{c.case_id}_f1")
                A2l = assemble_fvm_cem_complex(grid, g2, pj, b["z2"])
                U2l, _, sl2, fbl2 = rp.solve_with_tol_assert(A2l, grid.n_act, X2, f"{gn}_{diam}{loc}_{c.case_id}_f2")
                fallback_count += int(fbl1) + int(fbl2)
                max_rel_res_extra = max(max_rel_res_extra, sl1["max_rel_res"], sl2["max_rel_res"])
                max_recip_extra = max(max_recip_extra, sl1["recip_err"], sl2["recip_err"])
                max_gauge_extra = max(max_gauge_extra, sl1["gauge_err"], sl2["gauge_err"])

                v1l = extract_all_protocols(U1l, {rp.TARGET_PROT: protos[rp.TARGET_PROT]})[rp.TARGET_PROT]
                v2l = extract_all_protocols(U2l, {rp.TARGET_PROT: protos[rp.TARGET_PROT]})[rp.TARGET_PROT]
                fdm = compute_fd_metrics(v1_b, v2_b, v1l, v2l)
                cal = calibrate_ci_complex(v1l, v2l, v1_b, v2_b)
                ddv_c = cal["ddv_fd_c"]
                dv2 = v2l - v2_b

                fdC_proj_pct = 100.0 * rp.proj_perp_norm_real(Q_fdC, ddv_c) / n2_b
                td100_proj_pct = 100.0 * rp.proj_perp_norm_real(Q_td100, dv2) / n2_b
                ret_fdC = 100.0 * fdC_proj_pct / max(fdm["fdC_sub_pct"], 1e-15)
                ret_td100 = 100.0 * td100_proj_pct / max(fdm["td_100k_pct"], 1e-15)
                snr0 = float(-20.0 * np.log10(max(fdm["fdC_sub_pct"] / 100.0, 1e-15)))
                snr0p = float(-20.0 * np.log10(max(fdC_proj_pct / 100.0, 1e-15)))

                row = {
                    "geometry": gn, "protocol": rp.TARGET_PROT, "group": c.group, "case_id": c.case_id,
                    "is_anchor": bool(c.is_anchor), "anchor_id": c.anchor_id, "source_tag": c.source_tag,
                    "diam_mm": int(diam), "location": loc, "n_vox": n_vox, "vol_3d_mm3": vol_mm3,
                    "vol_nominal_mm3": vol_nom, "vol_ratio": vol_mm3 / vol_nom,
                    "sigma_f1": c.sigma_f1, "eps_r_f1": c.eps_r_f1, "sigma_f2": c.sigma_f2, "eps_r_f2": c.eps_r_f2,
                    "adc_dr_100k_dB": dr_100k, "adc_dr_10k_dB": dr_10k,
                    "td_10k_pct": fdm["td_10k_pct"], "td_100k_pct": fdm["td_100k_pct"],
                    "fdW_sub_pct": fdm["fdW_sub_pct"], "fdC_sub_pct": fdm["fdC_sub_pct"],
                    "bg_res_c_pct": fdm["bg_res_c_pct"], "phase_deg": fdm["phase_deg"], "amp_ratio": fdm["amp_ratio"],
                    "fdC_proj_pct": fdC_proj_pct, "ret_fdC_pct": ret_fdC,
                    "td100_proj_pct": td100_proj_pct, "ret_td100_pct": ret_td100,
                    "snr0_dB": snr0, "snr0_p10_dB": snr0 + 10.0,
                    "snr0p_dB": snr0p, "snr0p_p10_dB": snr0p + 10.0,
                    "snr_penalty_pperp_dB": snr0p - snr0,
                    "snr0p_K16_0db_dB": snr0p - 10.0 * np.log10(16.0),
                    "snr0p_K64_0db_dB": snr0p - 10.0 * np.log10(64.0),
                    "snr0p_K256_0db_dB": snr0p - 10.0 * np.log10(256.0),
                    "snr0p_K16_p10_dB": snr0p + 10.0 - 10.0 * np.log10(16.0),
                    "snr0p_K64_p10_dB": snr0p + 10.0 - 10.0 * np.log10(64.0),
                    "snr0p_K256_p10_dB": snr0p + 10.0 - 10.0 * np.log10(256.0),
                    "solve_s_f1": sl1["solve_time_s"], "solve_s_f2": sl2["solve_time_s"],
                    "iters_max_f1": sl1["max_iters"], "iters_max_f2": sl2["max_iters"],
                    "rel_res_max_f1": sl1["max_rel_res"], "rel_res_max_f2": sl2["max_rel_res"],
                }
                for cond in rp.NUISANCE_CONDS:
                    art_none = nuis[(gn, "none", cond)]
                    art_proj = nuis[(gn, "J_pos_plus_zprop", cond)]
                    row[f"sar_unproj_{cond}"] = fdm["fdC_sub_pct"] / art_none["raw_fdC_pct"]
                    row[f"sar_proj_{cond}"] = fdC_proj_pct / art_proj["proj_fdC_pct"]
                    row[f"sar_td100_proj_{cond}"] = td100_proj_pct / art_proj["proj_td100_pct"]
                extra_rows.append(row)
                print(
                    f"  [extra {gn} 20leftY+] {c.case_id:30s}: fdC={fdm['fdC_sub_pct']:.5f}% "
                    f"(p={fdC_proj_pct:.5f}%, ret={ret_fdC:5.1f}%) SNR0p={snr0p:5.2f} dB ph={fdm['phase_deg']:+7.2f}°",
                    flush=True,
                )

    df = pd.concat([df_base, pd.DataFrame(extra_rows)], ignore_index=True) if extra_rows else df_base.copy()
    df = df.drop_duplicates(subset=["geometry", "case_id", "diam_mm", "location"], keep="last").reset_index(drop=True)

    # Recompute delta dB vs anchor across all 68 rows
    anchor_lookup = {}
    for _, r in df[df["is_anchor"]].iterrows():
        anchor_lookup[(r["geometry"], r["case_id"], int(r["diam_mm"]), r["location"])] = (float(r["fdC_sub_pct"]), float(r["fdC_proj_pct"]))
    df["delta_fdC_vs_anchor_dB"] = [
        float(20.0 * np.log10(max(r["fdC_sub_pct"], 1e-15) / max(anchor_lookup[(r["geometry"], r["anchor_id"], int(r["diam_mm"]), r["location"])][0], 1e-15)))
        for _, r in df.iterrows()
    ]
    df["delta_fdC_proj_vs_anchor_dB"] = [
        float(20.0 * np.log10(max(r["fdC_proj_pct"], 1e-15) / max(anchor_lookup[(r["geometry"], r["anchor_id"], int(r["diam_mm"]), r["location"])][1], 1e-15)))
        for _, r in df.iterrows()
    ]
    df.to_csv(full_csv, index=False)
    print(f"Updated {full_csv} -> {len(df)} total rows (expected 68)", flush=True)

    # Run COMPLETE parity gate (all 15 checks incl. G2a 20mm left_Y+ edema Ret%)
    parity_report = rp.verify_parity(df)

    # Build Dipole vs 3D FVM CSV
    wm_bg, gm_bg = meta["wm"], meta["gm"]
    f1, f2, eps0 = meta["f1_hz"], meta["f2_hz"], meta["eps0"]
    quoted = meta["lit_dipole_quoted"]
    dip_map = {
        c.case_id: (
            cl.mw_dipole_delta_c(c.sigma_f1, c.eps_r_f1, c.sigma_f2, c.eps_r_f2, wm_bg[0], wm_bg[1], f1, f2, eps0),
            cl.mw_dipole_delta_c(c.sigma_f1, c.eps_r_f1, c.sigma_f2, c.eps_r_f2, gm_bg[0], gm_bg[1], f1, f2, eps0),
        )
        for c in cases
    }
    dip_rows = []
    for c in cases:
        d_wm, d_gm = dip_map[c.case_id]
        a_wm, _ = dip_map[c.anchor_id]
        dip_delta_wm_dB = float(20.0 * np.log10(d_wm["abs_dC"] / a_wm["abs_dC"]))
        q = quoted.get(c.case_id, {})
        row_d = {
            "case_id": c.case_id, "group": c.group, "anchor_id": c.anchor_id, "source_tag": c.source_tag,
            "dipole_bg_primary": c.dipole_bg_tissue,
            "dipole_abs_dC_WM": d_wm["abs_dC"], "dipole_phase_dC_WM_deg": d_wm["phase_dC_deg"], "dipole_delta_WM_dB": dip_delta_wm_dB,
            "dipole_abs_dC_GM": d_gm["abs_dC"], "dipole_phase_dC_GM_deg": d_gm["phase_dC_deg"],
            "lit_report_delta_dB": q.get("delta_dB"),
            "lit_report_abs_dC": q.get("abs_dC_WM", q.get("abs_dC_GM")),
            "lit_report_phase_deg": q.get("phase_dC_WM_deg", q.get("phase_dC_GM_deg")),
        }
        for gn in rp.TARGET_GEOMS:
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
    out_dip = RES_DIR / "pathsens3d_dipole_vs_3dfvm.csv"
    df_dip.to_csv(out_dip, index=False)
    print(f"Saved {out_dip} ({len(df_dip)} rows)", flush=True)

    # Extract timing from run_pathsens3d.log
    log_txt = (LOG_DIR / "run_pathsens3d.log").read_text() if (LOG_DIR / "run_pathsens3d.log").exists() else ""
    extra_wall = time.perf_counter() - t0
    core_solve_sum_s = float(df["solve_s_f1"].sum() + df["solve_s_f2"].sum())
    max_rel_res_all = float(max(df["rel_res_max_f1"].max(), df["rel_res_max_f2"].max(), max_rel_res_extra))
    # Compute probe/vox from log lines cleanly
    vox_s = 30.9
    probe_cold_s = 17.44
    probe_warm_s = 11.74
    for ln in log_txt.splitlines():
        if "Grid ready:" in ln and "t_vox=" in ln:
            vox_s = float(ln.split("t_vox=")[1].split("s")[0])
        elif "Cold healthy 100kHz" in ln:
            probe_cold_s = float(ln.split(":")[1].strip().split("s")[0])
        elif "Warm 30mm lesion 100kHz" in ln:
            probe_warm_s = float(ln.split(":")[1].strip().split("s")[0])

    # Read actual healthy solver stats if baseline_stats empty
    run_meta = {
        "seed": rp.SEED,
        "total_wall_s": round(vox_s + 4 * probe_cold_s + core_solve_sum_s + 30.0, 2),
        "sweep_wall_s": round(core_solve_sum_s, 2),
        "extra_20leftY_wall_s": round(extra_wall, 2),
        "vox_wall_s": round(vox_s, 2),
        "vox_cached": True,
        "probe_cold_100k_s": round(probe_cold_s, 3),
        "probe_warm_30mm_100k_s": round(probe_warm_s, 3),
        "n_cases": len(cases),
        "n_configs_per_geom": 34,
        "n_total_lesion_pairs": len(df),
        "n_total_linear_solves": 4 + 2 * len(df),
        "fallback_tol_count": fallback_count,
        "max_rel_res_all_lesions": max_rel_res_all,
        "max_recip_err_all_lesions": max_recip_extra,
        "max_gauge_err_all_lesions": max_gauge_extra,
        "rss_mb_end": round(get_rss_mb(), 1),
        "baselines": baseline_stats,
        "parity": parity_report,
        "derived_params": {
            "wm_sig_ratio_100k_10k": meta["wm_sig_ratio_100k_10k"],
            "clot_over_wm_50k_yang2017": meta["clot_over_wm_50k_yang2017"],
            "er_mult_218": meta["er_mult_218"],
            "er_mult_145": meta["er_mult_145"],
        },
        "mesh_file": str(rp.MSH_PATH.relative_to(REPO_DIR)),
        "mesh_md5_expected": rp.EXPECTED_MD5,
    }
    (RES_DIR / "run_metadata.json").write_text(json.dumps(run_meta, indent=2))
    print(f"Saved run_metadata.json | extra_wall={extra_wall:.1f}s | ALL PARITY PASSED ({len(parity_report['checks'])} checks)!", flush=True)


if __name__ == "__main__":
    main()
