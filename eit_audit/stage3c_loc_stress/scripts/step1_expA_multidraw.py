#!/usr/bin/env python3
"""Step 1 — Exp A: Multi-Draw (n_jitter=5) Cross-Subject P_perp & Soft Shrinkage.

Executes core 5 head/placement conditions on Zenodo 3888381 (single-anatomy
parametric cross-subject proxies):
  D1_matched, D2_spongiosa, skull_0.5x, skull_2.0x, ring_z_plus4mm
(scalp_0.7x/1.4x trimmed cleanly per Step 0 timing-budget priority rule (i).)

Compares hard projectors (none, J_pz_svd_r16, r24, r32, J_pos_all_r32, J_pos_plus_zprop r48)
AND soft/Tikhonov nuisance damping P_lam = I - U diag(s_i^2 / (s_i^2 + lam^2)) U^T
tuned strictly on D1 (NO peeking at OOD!).

Saves:
  - results/expA_multidraw_pperp.csv   (per-draw & per-projector metrics)
  - results/expA_summary_stats.csv     (mean, SD, median, min, max across n_jitter=5)
  - results/expA_projector_meta.json   (SVD spectrum, D1-tuned soft lambdas, solver stats)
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
import loc_stress_common as lsc  # noqa: E402

sc = lsc.sc

CORE5_CONDS = ("D1_matched", "D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm")
SOFT_GRID_REL = (0.001, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", type=str, default=",".join(CORE5_CONDS))
    ap.add_argument("--n-jitter", type=int, default=5)
    ap.add_argument("--include-scalp", action="store_true")
    return ap.parse_args()


def tune_soft_lambda_on_d1(s_pz: np.ndarray, target_supp_frac: float) -> tuple[float, float, float]:
    """Find LARGEST lambda (smallest eff_rank) such that D1 analytical nuisance suppression >= target_supp_frac.

    D1 expected nuisance residual energy under unit isotropic coords:
      E_res(lam) = sum_i (lam^2 / (s_i^2 + lam^2))^2 * s_i^2
      E_tot      = sum_i s_i^2
      supp_frac  = 1 - E_res(lam) / E_tot
    NO peeking at OOD data or lesion templates!
    """
    s2 = s_pz ** 2
    e_tot = float(np.sum(s2))
    s_max = float(s_pz[0])
    # Log-spaced search over rel_lam in [1e-5, 2.0]
    grid = np.logspace(-5, np.log10(2.0), 4000) * s_max
    best = (float(grid[0]), float(grid[0] / s_max), lsc.soft_effective_rank(s_pz, float(grid[0])))
    for lam in grid:
        res_frac = (lam ** 2) / (s2 + lam ** 2)
        e_res = float(np.sum((res_frac ** 2) * s2))
        supp = 1.0 - e_res / max(e_tot, 1e-30)
        if supp >= target_supp_frac:
            best = (float(lam), float(lam / s_max), lsc.soft_effective_rank(s_pz, float(lam)))
    return best


def main():
    args = parse_args()
    t0 = time.perf_counter()
    lsc.ensure_dirs()

    conds = [c.strip() for c in args.conds.split(",") if c.strip()]
    if args.include_scalp:
        for sc_c in ("scalp_0.7x", "scalp_1.4x"):
            if sc_c not in conds:
                conds.append(sc_c)
    n_j = int(args.n_jitter)

    print(f"=== STEP 1 (EXP A): conds={conds}, n_jitter={n_j} ===", flush=True)
    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, _ = sc.load_target_cases()
    protos = sc.build_protocols(lsc.TARGET_PROTS)
    p_opp_obj = protos["opp_unique_d8"][0]
    draws_t, draws_z = sc.get_rng_draws(lsc.SEED)

    base_store = dict(np.load(lsc.PRIOR_BASE_CACHE))
    prior_pert = dict(np.load(lsc.PRIOR_PERT_CACHE))
    ctr_store = dict(np.load(lsc.PRIOR_CTR_CACHE))
    extra_pert = dict(np.load(lsc.NEW_PERT_CACHE)) if lsc.NEW_PERT_CACHE.exists() else {}

    def _has_pert(gn, cond, pfx, di):
        if gn == "G2a":
            k1, k2 = f"{gn}_{cond}_{pfx}_d{di}_U1", f"{gn}_{cond}_{pfx}_d{di}_U2"
        else:
            k1, k2 = f"{gn}_{cond}_{pfx}_d{di}_v1_opp8", f"{gn}_{cond}_{pfx}_d{di}_v2_opp8"
        if k1 in prior_pert and k2 in prior_pert:
            return prior_pert, k1, k2
        if k1 in extra_pert and k2 in extra_pert:
            return extra_pert, k1, k2
        return None, k1, k2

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
        try:
            sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, gam, patches, z), grid.n_act, 16, omega=lsc.OMEGA, maxiter=2)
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

    def _get_pert(gn, cond, base, pfx, di, dth, dz_arr):
        src, k1, k2 = _has_pert(gn, cond, pfx, di)
        if src is not None:
            if gn == "G2a":
                return sc.extract_all_protocols(src[k1], protos), sc.extract_all_protocols(src[k2], protos)
            return {"opp_unique_d8": src[k1]}, {"opp_unique_d8": src[k2]}
        th0, zs0, _ = sc.make_geom_coords(gn)
        patches, _ = sc.build_smooth_electrodes(grid, th0 + dth, zs0 + base["dz"] + dz_arr, 5.0, 5.0, diel["a_elec_m2"])
        _warmup(base["gam1"], patches, base["z1"])
        if gn == "G2a":
            U1, _, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, base["gam1"], patches, base["z1"]), grid.n_act, x0=base["X1"].copy())
            U2, _, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, base["gam2"], patches, base["z2"]), grid.n_act, x0=base["X2"].copy())
            _track(st1); _track(st2)
            extra_pert[k1], extra_pert[k2] = U1, U2
            return sc.extract_all_protocols(U1, protos), sc.extract_all_protocols(U2, protos)
        else:
            v1_o, _, st1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, base["gam1"], patches, base["z1"]), grid.n_act, base["X8_1"].copy(), p_opp_obj)
            v2_o, _, st2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, base["gam2"], patches, base["z2"]), grid.n_act, base["X8_2"].copy(), p_opp_obj)
            _track(st1); _track(st2)
            extra_pert[k1], extra_pert[k2] = v1_o, v2_o
            return {"opp_unique_d8": v1_o}, {"opp_unique_d8": v2_o}

    rows_draw = []
    meta_proj = {}
    ret_table = {}
    cid_hem = "hem_clot_yang16_cd_wmscaled"
    cid_gbm = "gbm_rasool_solid_flat_er15"
    cid_ed = "edema_moderate_030_flat"

    for gn in lsc.TARGET_GEOMS:
        prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
        gam1_d1, gam2_d1 = sc.make_gammas(grid, diel, diel["bg_d1"])
        b_d1 = {
            "U1": base_store[f"{gn}_D1_matched_U1"], "X1": base_store[f"{gn}_D1_matched_X1"],
            "U2": base_store[f"{gn}_D1_matched_U2"], "X2": base_store[f"{gn}_D1_matched_X2"],
            "X8_1": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X1"]),
            "X8_2": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X2"]),
            "gam1": gam1_d1, "gam2": gam2_d1, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": 0.0,
        }
        v1_d1 = sc.extract_all_protocols(b_d1["U1"], {p: protos[p] for p in prots_g})
        v2_d1 = sc.extract_all_protocols(b_d1["U2"], {p: protos[p] for p in prots_g})
        n2_d1 = {p: float(np.linalg.norm(v2_d1[p])) for p in prots_g}

        projs_ext, sv_info = lsc.build_d1_projectors_extended(grid, diel, protos, gn, b_d1, prots=prots_g)
        meta_proj[gn] = {}

        # Build projector list (hard + D1-tuned soft + fixed soft grid)
        proj_specs = {}  # p -> list of (name, kind, Q_or_lam, rank_or_erank)
        for p in prots_g:
            U_pz = projs_ext[p]["U_pz"]
            s_pz = projs_ext[p]["s_pz"]
            s_max = float(s_pz[0])
            specs = []
            for hname in lsc.HARD_PROJ_MODES:
                Q = projs_ext[p]["hard"][hname]
                specs.append((hname, "hard", Q, float(Q.shape[1])))

            # D1-tuned soft lambdas (NO peeking at OOD!)
            tuned_info = {}
            for tag, tgt in (("soft_d1_e99", 0.99), ("soft_d1_e995", 0.995), ("soft_d1_e999", 0.999)):
                lam, rlam, er = tune_soft_lambda_on_d1(s_pz, tgt)
                specs.append((tag, "soft", lam, er))
                tuned_info[tag] = {"target_d1_supp": tgt, "lam": lam, "rel_lam": rlam, "eff_rank": er}
            for rlam in SOFT_GRID_REL:
                lam = float(rlam * s_max)
                er = lsc.soft_effective_rank(s_pz, lam)
                specs.append((f"soft_rl{rlam:g}", "soft", lam, er))
            proj_specs[p] = specs
            meta_proj[gn][p] = {**sv_info[p], "d1_tuned_soft": tuned_info}
            print(f"  [{gn} {p:14s}] D1-tuned soft: " + ", ".join(f"{k}(rl={v['rel_lam']:.4f}, er={v['eff_rank']:.1f})" for k, v in tuned_info.items()), flush=True)

        # Compute D1 30 mm center projected target signals for SAR denominator
        sig_proj = {}  # (p, pname, cid) -> pct
        ret_table[gn] = {}
        for p in prots_g:
            ret_table[gn][p] = {}
            U_pz = projs_ext[p]["U_pz"]
            s_pz = projs_ext[p]["s_pz"]
            for cid in (cid_hem, cid_gbm, cid_ed):
                if gn == "G2a":
                    v1l = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U1"], {p: protos[p]})[p]
                    v2l = sc.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U2"], {p: protos[p]})[p]
                else:
                    v1l = ctr_store[f"G2b_D1_30ctr_{cid}_v1_opp8"]
                    v2l = ctr_store[f"G2b_D1_30ctr_{cid}_v2_opp8"]
                ddv_l = sc.calibrate_ci_complex(v1l, v2l, v1_d1[p], v2_d1[p])["ddv_fd_c"]
                raw_pct = 100.0 * float(np.linalg.norm(ddv_l)) / n2_d1[p]
                y_l = sc.to_real(ddv_l)
                for pname, kind, obj, er in proj_specs[p]:
                    if kind == "hard":
                        yp = y_l if obj.shape[1] == 0 else y_l - obj @ (obj.T @ y_l)
                    else:
                        yp = lsc.apply_soft_pperp(U_pz, s_pz, obj, y_l)
                    pp = 100.0 * float(np.linalg.norm(yp)) / n2_d1[p]
                    sig_proj[(p, pname, cid)] = pp
                    if cid == cid_hem:
                        ret_table[gn][p][pname] = {"eff_rank": er, "raw_pct": raw_pct, "proj_pct": pp, "ret_pct": 100.0 * pp / max(raw_pct, 1e-15)}

        # Loop over conditions
        for cond in conds:
            t_c = time.perf_counter()
            bg, dz = sc.get_bg_dict(diel, cond)
            g1, g2 = sc.make_gammas(grid, diel, bg)
            if cond == "D1_matched":
                base_c = b_d1
                v1_s, v2_s = v1_d1, v2_d1
            elif gn == "G2a":
                U1c, X1c = base_store[f"G2a_{cond}_U1"], base_store[f"G2a_{cond}_X1"]
                U2c, X2c = base_store[f"G2a_{cond}_U2"], base_store[f"G2a_{cond}_X2"]
                base_c = {"X1": X1c, "X2": X2c, "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": dz}
                v1_s = sc.extract_all_protocols(U1c, {p: protos[p] for p in prots_g})
                v2_s = sc.extract_all_protocols(U2c, {p: protos[p] for p in prots_g})
            else:
                v1_o, X8_1c = base_store[f"G2b_{cond}_v1_opp8"], base_store[f"G2b_{cond}_X8_1"]
                v2_o, X8_2c = base_store[f"G2b_{cond}_v2_opp8"], base_store[f"G2b_{cond}_X8_2"]
                base_c = {"X8_1": X8_1c, "X8_2": X8_2c, "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "dz": dz}
                v1_s, v2_s = {"opp_unique_d8": v1_o}, {"opp_unique_d8": v2_o}
            n2_s = {p: float(np.linalg.norm(v2_s[p])) for p in prots_g}

            # Solve / load n_j draws for BOTH tang025 and ax05
            pert_data = {"nl_tang_0.25": [], "nl_axial_0.5": []}
            for di in range(n_j):
                pert_data["nl_tang_0.25"].append(
                    (di, *_get_pert(gn, cond, base_c, "tang025", di, np.deg2rad(0.25) * draws_t[di], np.zeros(16)))
                )
                pert_data["nl_axial_0.5"].append(
                    (di, *_get_pert(gn, cond, base_c, "ax05", di, np.zeros(16), 0.5 * draws_z[di]))
                )
            # Save extra cache incrementally after each condition!
            if extra_pert:
                np.savez(lsc.NEW_PERT_CACHE, **extra_pert)

            # Evaluate each draw using condition's own subj_ci (per prompt; d1_ci already failed!)
            for p in prots_g:
                U_pz = projs_ext[p]["U_pz"]
                s_pz = projs_ext[p]["s_pz"]
                for ptag, items in pert_data.items():
                    for di, u1d, u2d in items:
                        ddv = sc.calibrate_ci_complex(u1d[p], u2d[p], v1_s[p], v2_s[p])["ddv_fd_c"]
                        raw_pct = 100.0 * float(np.linalg.norm(ddv)) / n2_s[p]
                        y = sc.to_real(ddv)
                        for pname, kind, obj, er in proj_specs[p]:
                            if kind == "hard":
                                yp = y if obj.shape[1] == 0 else y - obj @ (obj.T @ y)
                            else:
                                yp = lsc.apply_soft_pperp(U_pz, s_pz, obj, y)
                            res_pct = 100.0 * float(np.linalg.norm(yp)) / n2_s[p]
                            h_sig = sig_proj[(p, pname, cid_hem)]
                            g_sig = sig_proj[(p, pname, cid_gbm)]
                            e_sig = sig_proj[(p, pname, cid_ed)]
                            rows_draw.append({
                                "geometry": gn, "protocol": p, "cal_mode": "subj_ci",
                                "condition": cond, "perturbation": ptag, "draw_idx": int(di),
                                "proj_mode": pname, "proj_kind": kind, "eff_rank": round(er, 3),
                                "raw_fdC_pct": raw_pct, "proj_fdC_pct": res_pct,
                                "suppress_fdC": (raw_pct / res_pct) if res_pct > 1e-15 else float("nan"),
                                "sig_hem_wmsc_pct": h_sig, "sig_gbm_flat_pct": g_sig, "sig_edema_mod_pct": e_sig,
                                "hem_ret_pct": ret_table[gn][p][pname]["ret_pct"],
                                "sar_hem_wmsc": (h_sig / res_pct) if res_pct > 1e-12 else float("nan"),
                                "sar_gbm_flat": (g_sig / res_pct) if res_pct > 1e-12 else float("nan"),
                                "sar_edema_mod": (e_sig / res_pct) if res_pct > 1e-12 else float("nan"),
                            })
            print(f"  [COND {gn:3s} {cond:15s}] n_j={n_j} done in {time.perf_counter()-t_c:.1f}s | new_solves={n_solves} | fallbacks={n_fallbacks} | elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    df_d = pd.DataFrame(rows_draw)
    df_d.to_csv(lsc.RES_DIR / "expA_multidraw_pperp.csv", index=False)

    # Aggregate mean, SD, median, min, max across n_jitter draws
    gcols = ["geometry", "protocol", "cal_mode", "condition", "perturbation", "proj_mode", "proj_kind", "eff_rank", "hem_ret_pct", "sig_hem_wmsc_pct"]
    agg_rows = []
    for key, grp in df_d.groupby(gcols, sort=False):
        row = dict(zip(gcols, key))
        row["n_draws"] = int(len(grp))
        for col in ("raw_fdC_pct", "proj_fdC_pct", "suppress_fdC", "sar_hem_wmsc", "sar_gbm_flat", "sar_edema_mod"):
            v = grp[col].to_numpy(dtype=np.float64)
            row[f"{col}_mean"] = float(np.mean(v))
            row[f"{col}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            row[f"{col}_median"] = float(np.median(v))
            row[f"{col}_min"] = float(np.min(v))
            row[f"{col}_max"] = float(np.max(v))
        agg_rows.append(row)
    df_s = pd.DataFrame(agg_rows)
    df_s.to_csv(lsc.RES_DIR / "expA_summary_stats.csv", index=False)

    meta = {
        "conds_executed": conds,
        "n_jitter": n_j,
        "cal_mode": "subj_ci (d1_ci omitted per stage3c_cross_subj_loc3d failure: SAR 0.04-0.38)",
        "n_solves_new": n_solves,
        "fallback_tol_count": n_fallbacks,
        "max_rel_res": max_rel_res,
        "max_recip_err": max_recip,
        "max_gauge_err": max_gauge,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_mb_end": round(sc.get_rss_mb(), 1),
        "projector_svd_and_d1_soft": meta_proj,
        "hem30ctr_retention": ret_table,
        "scope_note": f"Executed core conds={conds} x n_jitter={n_j} (scalp_0.7x/1.4x trimmed cleanly per timing budget if not listed). Single-anatomy parametric cross-subject proxies on Zenodo 3888381.",
    }
    (lsc.RES_DIR / "expA_projector_meta.json").write_text(json.dumps(meta, indent=2))

    # Print crisp executive summary
    print("\n=== EXP A SUMMARY: SAR_hem_wmsc mean±SD (min..max) across n_jitter draws (subj_ci) ===", flush=True)
    for pt in ("nl_tang_0.25", "nl_axial_0.5"):
        print(f"\n  Perturbation: {pt}")
        for gn, pr in lsc.CONFIG_LIST:
            print(f"    {gn} {pr}:")
            for pm in ("J_pz_svd_r16", "J_pz_svd_r24", "J_pz_svd_r32", "J_pos_all_r32", "J_pos_plus_zprop", "soft_d1_e99", "soft_d1_e995"):
                sub = df_s[(df_s["geometry"] == gn) & (df_s["protocol"] == pr) & (df_s["perturbation"] == pt) & (df_s["proj_mode"] == pm)]
                if len(sub) == 0:
                    continue
                parts = [f"{r['condition'][:6]}:{r['sar_hem_wmsc_mean']:.1f}±{r['sar_hem_wmsc_sd']:.1f}" for _, r in sub.iterrows()]
                print(f"      {pm:17s} (er={sub['eff_rank'].iloc[0]:4.1f}, ret={sub['hem_ret_pct'].iloc[0]:4.1f}%): " + " | ".join(parts))
    print(f"\nEXP A DONE in {time.perf_counter()-t0:.1f}s | new_solves={n_solves} | fallbacks={n_fallbacks} | max_res={max_rel_res:.2e}", flush=True)


if __name__ == "__main__":
    main()
