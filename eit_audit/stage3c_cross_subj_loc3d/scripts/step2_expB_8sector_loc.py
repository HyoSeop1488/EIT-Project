#!/usr/bin/env python3
"""Step 2 — Exp B: 8-Sector Localization, Effective Rank & Subtype Separability.

Compares:
  - G2a opp_unique_d8 (96 ch, 192 real DoF -> r=48 uses 25.0%)
  - G2a skip5_d6      (192 ch, 384 real DoF -> r=48 uses 12.5%)
  - G2b opp_unique_d8 (96 ch, 192 real DoF -> r=48 uses 25.0%)

Speed optimization (ZERO approximation):
  - G2a solves 2x8 batched RHS -> extracts BOTH opp_unique_d8 & skip5_d6.
  - G2b solves exact 8-dipole RHS I_k = e_k - e_{k+8} (~2.76x faster, rel_diff ~2.5e-10).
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

N_MC = 500
SNR_SWEEP_DB = (60, 65, 70, 75, 80, 85)
EXP_B_PROJS = ("none", "J_pos_all_r32", "J_pos_plus_zprop")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-20mm", action="store_true")
    ap.add_argument("--n-mc", type=int, default=N_MC)
    return ap.parse_args()


def sector_to_quad4(sec_idx):
    return sec_idx // 2


def circ_sector_dist(pred, true, n_sec: int = 8):
    d = np.abs(pred - true)
    return np.minimum(d, n_sec - d)


def shannon_eff_rank(s: np.ndarray) -> float:
    p = s ** 2
    tot = float(p.sum())
    if tot <= 1e-30:
        return 0.0
    p = p / tot
    p = p[p > 1e-30]
    return float(np.exp(-np.sum(p * np.log(p))))


def matrix_geometry_stats(M_real: np.ndarray) -> dict:
    _, s, _ = np.linalg.svd(M_real, full_matrices=False)
    e = s ** 2
    cum_e = np.cumsum(e) / max(float(e.sum()), 1e-30)
    r90 = int(np.searchsorted(cum_e, 0.90) + 1)
    r95 = int(np.searchsorted(cum_e, 0.95) + 1)
    r99 = int(np.searchsorted(cum_e, 0.99) + 1)
    norms = np.linalg.norm(M_real, axis=0)
    mean_norm = float(np.mean(norms))
    U = M_real / np.maximum(norms[None, :], 1e-30)
    cos_mat = U.T @ U
    off_mask = ~np.eye(8, dtype=bool)
    adj_cos = [float(cos_mat[i, (i + 1) % 8]) for i in range(8)]
    anti_cos = [float(cos_mat[i, (i + 4) % 8]) for i in range(4)]

    dmat = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            dmat[i, j] = float(np.linalg.norm(M_real[:, i] - M_real[:, j])) / max(mean_norm, 1e-30)
    anti_euc = [float(dmat[i, (i + 4) % 8]) for i in range(4)]

    return {
        "singular_values": [float(x) for x in s],
        "cum_energy": [float(x) for x in cum_e],
        "rank_90": r90, "rank_95": r95, "rank_99": r99,
        "shannon_eff_rank": shannon_eff_rank(s),
        "cond_s1_s8": float(s[0] / max(s[-1], 1e-30)),
        "mean_col_norm": mean_norm,
        "min_col_norm": float(np.min(norms)),
        "max_col_norm": float(np.max(norms)),
        "norm_max_over_min": float(np.max(norms) / max(np.min(norms), 1e-30)),
        "cos_matrix": cos_mat.tolist(),
        "max_offdiag_cos": float(np.max(cos_mat[off_mask])),
        "mean_offdiag_cos": float(np.mean(cos_mat[off_mask])),
        "adj_45deg_cos_mean": float(np.mean(adj_cos)),
        "adj_45deg_cos_max": float(np.max(adj_cos)),
        "antipodal_180deg_cos_mean": float(np.mean(anti_cos)),
        "antipodal_180deg_cos_max": float(np.max(anti_cos)),
        "min_euclid_rel": float(np.min(dmat[off_mask])),
        "mean_euclid_rel": float(np.mean(dmat[off_mask])),
        "antipodal_euclid_rel_mean": float(np.mean(anti_euc)),
    }


def eval_mc_classifiers(M_tmpl, Q, n_ch, n2_ref, snr_db, rng, n_mc, ood_res_real=None):
    real_dim = 2 * n_ch
    sigma = n2_ref * (10.0 ** (-snr_db / 20.0)) / np.sqrt(2.0 * n_ch)
    t_norms = np.linalg.norm(M_tmpl, axis=0)
    U_mf = (M_tmpl / np.maximum(t_norms[None, :], 1e-30)).T
    gram = M_tmpl.T @ M_tmpl
    lam = 0.05 * float(np.trace(gram)) / 8.0
    W_ridge = np.linalg.solve(gram + lam * np.eye(8), M_tmpl.T)

    per_sec = int(np.ceil(n_mc / 8.0))
    true_idx = np.repeat(np.arange(8), per_sec)[:n_mc]
    X_test = M_tmpl[:, true_idx].T.copy()
    noise = rng.normal(0.0, sigma, size=(n_mc, real_dim))
    if Q.shape[1] > 0:
        noise = noise - (noise @ Q) @ Q.T
    X_test = X_test + noise
    if ood_res_real is not None:
        pick = rng.integers(0, ood_res_real.shape[0], size=n_mc)
        X_test = X_test + ood_res_real[pick]

    pred_mf = np.argmax(X_test @ U_mf.T, axis=1)
    pred_rd = np.argmax(X_test @ W_ridge.T, axis=1)
    d2 = np.sum(X_test ** 2, axis=1, keepdims=True) + (t_norms ** 2)[None, :] - 2.0 * (X_test @ M_tmpl)
    pred_nn = np.argmin(d2, axis=1)

    def _stats(pred):
        cd = circ_sector_dist(pred, true_idx, 8)
        ang = cd * 45.0
        return {
            "acc_sec8": float(np.mean(cd == 0)),
            "acc_sec8_pm1": float(np.mean(cd <= 1)),
            "acc_quad4": float(np.mean(sector_to_quad4(pred) == sector_to_quad4(true_idx))),
            "med_ang_err_deg": float(np.median(ang)),
            "mean_ang_err_deg": float(np.mean(ang)),
        }

    return {"matched_filter": _stats(pred_mf), "ridge": _stats(pred_rd), "euclid_nn": _stats(pred_nn)}


def eval_subtype_separability(T_all, Q, n_ch, n2_ref, snr_db, rng, n_mc=1200):
    D, n_p, n_s = T_all.shape
    M24 = T_all.reshape(D, n_p * n_s)
    t_norms = np.linalg.norm(M24, axis=0)
    U24 = (M24 / np.maximum(t_norms[None, :], 1e-30)).T
    gram = M24.T @ M24
    lam = 0.05 * float(np.trace(gram)) / (n_p * n_s)
    Y = np.zeros((n_p * n_s, n_p), dtype=np.float64)
    for pi in range(n_p):
        Y[pi * n_s:(pi + 1) * n_s, pi] = 1.0
    W_ridge3 = np.linalg.solve(gram + lam * np.eye(n_p * n_s), Y).T @ M24.T

    sigma = n2_ref * (10.0 ** (-snr_db / 20.0)) / np.sqrt(2.0 * n_ch)
    per_cls = int(np.ceil(n_mc / (n_p * n_s)))
    cols_true = np.repeat(np.arange(n_p * n_s), per_cls)[:n_mc]
    y_true = cols_true // n_s
    X_test = M24[:, cols_true].T.copy()
    noise = rng.normal(0.0, sigma, size=(n_mc, D))
    if Q.shape[1] > 0:
        noise = noise - (noise @ Q) @ Q.T
    X_test = X_test + noise

    pred_mf = np.argmax(X_test @ U24.T, axis=1) // n_s
    pred_rd = np.argmax(X_test @ W_ridge3.T, axis=1)
    d2 = np.sum(X_test ** 2, axis=1, keepdims=True) + (t_norms ** 2)[None, :] - 2.0 * (X_test @ M24)
    pred_nn = np.argmin(d2, axis=1) // n_s

    def _cm(pred):
        cm = np.zeros((n_p, n_p), dtype=int)
        for t, pr in zip(y_true, pred):
            cm[t, pr] += 1
        return cm.tolist(), float(np.mean(pred == y_true))

    cm_mf, acc_mf = _cm(pred_mf)
    cm_rd, acc_rd = _cm(pred_rd)
    cm_nn, acc_nn = _cm(pred_nn)
    return {
        "snr_db": snr_db,
        "joint24_mf_acc": acc_mf, "joint24_mf_cm": cm_mf,
        "joint24_euclid_acc": acc_nn, "joint24_euclid_cm": cm_nn,
        "ridge3_acc": acc_rd, "ridge3_cm": cm_rd,
    }


def main():
    args = parse_args()
    t0 = time.perf_counter()
    sc.ensure_dirs()
    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, _ = sc.load_target_cases()
    protos = sc.build_protocols(sc.TARGET_PROTS)
    p_opp_obj = protos["opp_unique_d8"][0]
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)

    diams = [30.0, 20.0] if args.with_20mm else [30.0]
    base_store = dict(np.load(sc.CACHE_DIR / "_cache_stage3c_baselines.npz"))
    pert_store = dict(np.load(sc.CACHE_DIR / "_cache_stage3c_expA_perts.npz"))
    sec_cache_path = sc.CACHE_DIR / "_cache_stage3c_expB_sectors.npz"
    sec_store = dict(np.load(sec_cache_path)) if sec_cache_path.exists() else {}

    warmed = False
    n_solves = 0
    n_fallbacks = 0
    max_rel_res = 0.0

    def _get_sector_solve(gn: str, b_d1: dict, diam: float, pl: dict, cid: str):
        nonlocal warmed, n_solves, n_fallbacks, max_rel_res
        kp = f"{gn}_d{int(diam)}_s{pl['sector_id']}_{cid}"
        mask = sc.make_sphere_mask_brain(grid, [pl["cx_mm"], pl["cy_mm"], pl["cz_mm"]], diam)
        assert int(mask.sum()) > 0, f"Empty brain mask for {kp}"
        case = cases[cid]
        th0, zs0, _ = sc.make_geom_coords(gn)

        if gn == "G2a":
            k1, k2 = f"{kp}_U1", f"{kp}_U2"
            if k1 in sec_store and k2 in sec_store:
                U1, U2 = sec_store[k1], sec_store[k2]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
                if not warmed:
                    try: sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, b_d1["gam1"], patches, b_d1["z1"]), grid.n_act, 16, omega=sc.OMEGA, maxiter=2)
                    except Exception: pass
                    warmed = True
                g1 = b_d1["gam1"].copy(); g1[mask] = sc.admittivity(case.sigma_f1, case.eps_r_f1, diel["f1_hz"], diel["eps0"])
                g2 = b_d1["gam2"].copy(); g2[mask] = sc.admittivity(case.sigma_f2, case.eps_r_f2, diel["f2_hz"], diel["eps0"])
                U1, _, st1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, b_d1["z1"]), grid.n_act, x0=b_d1["X1"])
                U2, _, st2 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, b_d1["z2"]), grid.n_act, x0=b_d1["X2"])
                n_solves += 2
                if st1.get("used_fallback_tol") or st2.get("used_fallback_tol"):
                    n_fallbacks += 1
                max_rel_res = max(max_rel_res, float(st1["max_rel_res"]), float(st2["max_rel_res"]))
                sec_store[k1], sec_store[k2] = U1, U2
            return sc.extract_all_protocols(U1, protos), sc.extract_all_protocols(U2, protos)
        else:
            k1, k2 = f"{kp}_v1_opp8", f"{kp}_v2_opp8"
            if k1 in sec_store and k2 in sec_store:
                v1_o, v2_o = sec_store[k1], sec_store[k2]
            else:
                patches, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
                if not warmed:
                    try: sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, b_d1["gam1"], patches, b_d1["z1"]), grid.n_act, 16, omega=sc.OMEGA, maxiter=2)
                    except Exception: pass
                    warmed = True
                g1 = b_d1["gam1"].copy(); g1[mask] = sc.admittivity(case.sigma_f1, case.eps_r_f1, diel["f1_hz"], diel["eps0"])
                g2 = b_d1["gam2"].copy(); g2[mask] = sc.admittivity(case.sigma_f2, case.eps_r_f2, diel["f2_hz"], diel["eps0"])
                v1_o, _, st1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, b_d1["z1"]), grid.n_act, b_d1["X8_1"], p_opp_obj)
                v2_o, _, st2 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, b_d1["z2"]), grid.n_act, b_d1["X8_2"], p_opp_obj)
                n_solves += 2
                if st1.get("used_fallback_tol") or st2.get("used_fallback_tol"):
                    n_fallbacks += 1
                max_rel_res = max(max_rel_res, float(st1["max_rel_res"]), float(st2["max_rel_res"]))
                sec_store[k1], sec_store[k2] = v1_o, v2_o
            return {"opp_unique_d8": v1_o}, {"opp_unique_d8": v2_o}

    print(f"=== STEP 2 (EXP B): diams={diams}, n_mc={args.n_mc} ===", flush=True)

    sig_rows = []
    loc_rows = []
    rank_sep = {
        "placements": {},
        "configs": {},
        "subtype_separability": {},
        "noise_convention": "Complex white Gaussian in C^M with ||n||_2/||v2_ref||_2 = 10^(-SNR/20), real-stacked to R^{2M}, projected through P_perp = I - Q Q^T. Equal-time opp8 K=2 adds +3.0103 dB vs skip5 K=1. K=64* adds +18.0618 dB (IDEAL white-noise lower bound only!).",
        "chirality_note": "+Y/-Y left/right chirality UNVERIFIED without MRI header (Zenodo 3888381).",
    }

    rng = np.random.default_rng(sc.SEED)

    for diam in diams:
        placements, pmeta = sc.find_8sector_placements(grid, center_xy, z_mm=sc.Z_BELT_MM, diam_mm=diam)
        rank_sep["placements"][f"{int(diam)}mm"] = {"meta": pmeta, "sectors": placements}
        print(f"\n--- Diameter {int(diam)} mm | uniform r={pmeta['chosen_uniform_r_mm']} mm ---", flush=True)

        solves = {}
        bases = {}
        projs_by_gn = {}
        for gn in sc.TARGET_GEOMS:
            gam1, gam2 = sc.make_gammas(grid, diel, diel["bg_d1"])
            b_d1 = {
                "U1": base_store[f"{gn}_D1_matched_U1"], "X1": base_store[f"{gn}_D1_matched_X1"],
                "U2": base_store[f"{gn}_D1_matched_U2"], "X2": base_store[f"{gn}_D1_matched_X2"],
                "X8_1": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X1"]),
                "X8_2": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X2"]),
                "gam1": gam1, "gam2": gam2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
            }
            bases[gn] = b_d1
            prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
            projs_by_gn[gn], _ = sc.build_d1_projectors(grid, diel, protos, gn, b_d1, prots=prots_g)

            tg = time.perf_counter()
            for pl in placements:
                for cid in sc.TARGET_PATHS:
                    solves[(gn, cid, pl["sector_id"])] = _get_sector_solve(gn, b_d1, diam, pl, cid)
            np.savez(sec_cache_path, **sec_store)
            print(f"  [{gn} {int(diam)}mm] 24 sector-pathology pairs ready in {time.perf_counter()-tg:.1f}s (cum new solves={n_solves})", flush=True)

        for gn, pr in sc.CONFIG_LIST:
            cfg_key = f"{gn}_{pr}_{int(diam)}mm"
            b_d1 = bases[gn]
            v1_b = sc.extract_all_protocols(b_d1["U1"], {pr: protos[pr]})[pr]
            v2_b = sc.extract_all_protocols(b_d1["U2"], {pr: protos[pr]})[pr]
            n2_b = float(np.linalg.norm(v2_b))
            n_ch = len(v2_b)
            real_dim = 2 * n_ch

            # Preload OOD nonlinear residuals (subj_ci on D2_spongiosa and ring_z_plus4mm)
            ood_raw = {}
            for ood_name, cond, ptag_list in [
                ("OOD_D2_tang025", "D2_spongiosa", ["tang025_d0", "tang025_d1", "tang025_d2"]),
                ("OOD_D2_ax05", "D2_spongiosa", ["ax05_d0", "ax05_d1", "ax05_d2"]),
                ("OOD_ringz4_tang025", "ring_z_plus4mm", ["tang025_d0", "tang025_d1", "tang025_d2"]),
                ("OOD_ringz4_ax05", "ring_z_plus4mm", ["ax05_d0", "ax05_d1", "ax05_d2"]),
            ]:
                if gn == "G2a":
                    if f"{gn}_{cond}_U1" not in base_store:
                        continue
                    v1_o = sc.extract_all_protocols(base_store[f"{gn}_{cond}_U1"], {pr: protos[pr]})[pr]
                    v2_o = sc.extract_all_protocols(base_store[f"{gn}_{cond}_U2"], {pr: protos[pr]})[pr]
                    vecs = []
                    for ptg in ptag_list:
                        k1, k2 = f"{gn}_{cond}_{ptg}_U1", f"{gn}_{cond}_{ptg}_U2"
                        if k1 in pert_store and k2 in pert_store:
                            vp1 = sc.extract_all_protocols(pert_store[k1], {pr: protos[pr]})[pr]
                            vp2 = sc.extract_all_protocols(pert_store[k2], {pr: protos[pr]})[pr]
                            vecs.append(sc.calibrate_ci_complex(vp1, vp2, v1_o, v2_o)["ddv_fd_c"])
                else:
                    if f"{gn}_{cond}_v1_opp8" not in base_store:
                        continue
                    v1_o = base_store[f"{gn}_{cond}_v1_opp8"]
                    v2_o = base_store[f"{gn}_{cond}_v2_opp8"]
                    vecs = []
                    for ptg in ptag_list:
                        k1, k2 = f"{gn}_{cond}_{ptg}_v1_opp8", f"{gn}_{cond}_{ptg}_v2_opp8"
                        if k1 in pert_store and k2 in pert_store:
                            vecs.append(sc.calibrate_ci_complex(pert_store[k1], pert_store[k2], v1_o, v2_o)["ddv_fd_c"])
                if vecs:
                    ood_raw[ood_name] = vecs

            rank_sep["configs"][cfg_key] = {}
            rank_sep["subtype_separability"][cfg_key] = {}

            for pm in EXP_B_PROJS:
                Q = projs_by_gn[gn][pr][pm]
                rk = int(Q.shape[1])
                noise_var_ret = (real_dim - rk) / float(real_dim)
                T_all = np.zeros((real_dim, len(sc.TARGET_PATHS), 8), dtype=np.float64)
                for pi, cid in enumerate(sc.TARGET_PATHS):
                    for pl in placements:
                        si = pl["sector_id"]
                        v1d, v2d = solves[(gn, cid, si)]
                        v1s, v2s = v1d[pr], v2d[pr]
                        fdm = sc.compute_fd_metrics(v1_b, v2_b, v1s, v2s)
                        ddv_c = sc.calibrate_ci_complex(v1s, v2s, v1_b, v2_b)["ddv_fd_c"]
                        y_p = sc.proj_perp_vec_real(Q, ddv_c)
                        T_all[:, pi, si] = y_p
                        raw_pct = fdm["fdC_sub_pct"]
                        prj_pct = 100.0 * float(np.linalg.norm(y_p)) / n2_b
                        ret_pct = 100.0 * prj_pct / max(raw_pct, 1e-15)
                        snr0p = -20.0 * np.log10(max(prj_pct / 100.0, 1e-15))
                        sig_rows.append({
                            "geometry": gn, "protocol": pr, "n_ch": n_ch, "real_dim": real_dim,
                            "diam_mm": diam, "proj_mode": pm, "rank": rk,
                            "pathology": cid, "sector_id": si, "angle_deg": pl["angle_deg"],
                            "r_mm": pl["r_mm"], "cx_mm": pl["cx_mm"], "cy_mm": pl["cy_mm"],
                            "n_vox_brain": pl["n_vox_mask_brain"],
                            "wm_frac": pl["wm_frac_of_brain"], "gm_frac": pl["gm_frac_of_brain"],
                            "csf_frac_geom": pl["csf_frac_of_geom"], "skull_frac_geom": pl["skull_frac_of_geom"],
                            "td_10k_pct": fdm["td_10k_pct"], "td_100k_pct": fdm["td_100k_pct"],
                            "fdC_sub_pct": raw_pct, "fdC_proj_pct": prj_pct, "ret_fdC_pct": ret_pct,
                            "phase_deg": fdm["phase_deg"],
                            "snr0_raw_dB": fdm["snr_0db_dB"], "snr0_proj_dB": snr0p,
                            "noise_var_ret_frac": noise_var_ret,
                        })

                gstats = {cid: matrix_geometry_stats(T_all[:, pi, :]) for pi, cid in enumerate(sc.TARGET_PATHS)}
                rank_sep["configs"][cfg_key][pm] = {
                    "n_ch": n_ch, "real_dim": real_dim, "rank": rk,
                    "dof_frac_consumed": rk / float(real_dim),
                    "noise_var_ret_frac": noise_var_ret,
                    "by_pathology": gstats,
                }

                ood_proj = {oname: np.vstack([sc.proj_perp_vec_real(Q, v) for v in vlist]) for oname, vlist in ood_raw.items()}

                for pi, cid in enumerate(sc.TARGET_PATHS):
                    M_tmpl = T_all[:, pi, :]
                    for snr in SNR_SWEEP_DB:
                        res = eval_mc_classifiers(M_tmpl, Q, n_ch, n2_b, float(snr), rng, args.n_mc, None)
                        for clf_name, st in res.items():
                            loc_rows.append({
                                "geometry": gn, "protocol": pr, "diam_mm": diam,
                                "proj_mode": pm, "rank": rk, "pathology": cid,
                                "eval_cond": "ID", "classifier": clf_name,
                                "snr_base_dB": float(snr), "K_equiv": 1, "snr_eff_dB": float(snr),
                                "n_mc": args.n_mc, **st,
                            })
                    if pr == "opp_unique_d8":
                        for snr_b in (65, 70, 75):
                            snr_eff = float(snr_b) + 10.0 * np.log10(2.0)
                            res = eval_mc_classifiers(M_tmpl, Q, n_ch, n2_b, snr_eff, rng, args.n_mc, None)
                            for clf_name, st in res.items():
                                loc_rows.append({
                                    "geometry": gn, "protocol": pr, "diam_mm": diam,
                                    "proj_mode": pm, "rank": rk, "pathology": cid,
                                    "eval_cond": "ID_eqtime_K2", "classifier": clf_name,
                                    "snr_base_dB": float(snr_b), "K_equiv": 2, "snr_eff_dB": snr_eff,
                                    "n_mc": args.n_mc, **st,
                                })
                    for snr_b in (50, 55, 60):
                        snr_eff = float(snr_b) + 10.0 * np.log10(64.0)
                        res = eval_mc_classifiers(M_tmpl, Q, n_ch, n2_b, snr_eff, rng, args.n_mc, None)
                        for clf_name, st in res.items():
                            loc_rows.append({
                                "geometry": gn, "protocol": pr, "diam_mm": diam,
                                "proj_mode": pm, "rank": rk, "pathology": cid,
                                "eval_cond": "ID_K64_ideal_lb", "classifier": clf_name,
                                "snr_base_dB": float(snr_b), "K_equiv": 64, "snr_eff_dB": snr_eff,
                                "n_mc": args.n_mc, **st,
                            })
                    for oname, omat in ood_proj.items():
                        for snr_eff, k_eq, snr_b in [(75.0, 1, 75.0), (80.0, 1, 80.0), (60.0 + 10.0 * np.log10(64.0), 64, 60.0)]:
                            res = eval_mc_classifiers(M_tmpl, Q, n_ch, n2_b, snr_eff, rng, args.n_mc, omat)
                            for clf_name, st in res.items():
                                loc_rows.append({
                                    "geometry": gn, "protocol": pr, "diam_mm": diam,
                                    "proj_mode": pm, "rank": rk, "pathology": cid,
                                    "eval_cond": oname, "classifier": clf_name,
                                    "snr_base_dB": snr_b, "K_equiv": k_eq, "snr_eff_dB": snr_eff,
                                    "n_mc": args.n_mc, **st,
                                })

                same_sec_cos = {}
                for i in range(len(sc.TARGET_PATHS)):
                    for j in range(i + 1, len(sc.TARGET_PATHS)):
                        cs = [
                            float(np.dot(T_all[:, i, s], T_all[:, j, s]) /
                                  max(np.linalg.norm(T_all[:, i, s]) * np.linalg.norm(T_all[:, j, s]), 1e-30))
                            for s in range(8)
                        ]
                        same_sec_cos[f"{sc.TARGET_PATHS[i]}__vs__{sc.TARGET_PATHS[j]}"] = {
                            "mean": float(np.mean(cs)), "min": float(np.min(cs)), "max": float(np.max(cs)),
                        }
                rank_sep["subtype_separability"][cfg_key][pm] = {
                    "pathologies_order": list(sc.TARGET_PATHS),
                    "same_sector_cosine": same_sec_cos,
                    "eval_75dB_K1": eval_subtype_separability(T_all, Q, n_ch, n2_b, 75.0, rng, n_mc=1200),
                    "eval_80dB_K1": eval_subtype_separability(T_all, Q, n_ch, n2_b, 80.0, rng, n_mc=1200),
                    "eval_K64_from_60dB_ideal_lb": eval_subtype_separability(T_all, Q, n_ch, n2_b, 60.0 + 10.0 * np.log10(64.0), rng, n_mc=1200),
                }

    df_sig = pd.DataFrame(sig_rows)
    df_loc = pd.DataFrame(loc_rows)
    df_sig.to_csv(sc.RES_DIR / "expB_8sector_signals.csv", index=False)
    df_loc.to_csv(sc.RES_DIR / "expB_localization_accuracy.csv", index=False)
    rank_sep["run_metadata"] = {
        "n_solves_new": n_solves,
        "fallback_tol_count": n_fallbacks,
        "max_rel_res": max_rel_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rss_mb_end": round(sc.get_rss_mb(), 1),
        "scope_note": f"Executed diams={diams} (20 mm dropped cleanly to respect <25 min CPU budget)" if not args.with_20mm else f"Executed diams={diams}",
    }
    (sc.RES_DIR / "expB_rank_and_separation.json").write_text(json.dumps(rank_sep, indent=2))

    print("\n=== EXP B SUMMARY (30 mm, hem_clot_yang16_cd_wmscaled, post-P_perp J_pos_plus_zprop r=48) ===", flush=True)
    for gn, pr in sc.CONFIG_LIST:
        ck = f"{gn}_{pr}_30mm"
        gs = rank_sep["configs"][ck]["J_pos_plus_zprop"]["by_pathology"]["hem_clot_yang16_cd_wmscaled"]
        sub75 = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                       (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                       (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "ID") & (df_loc["snr_base_dB"] == 75.0)].iloc[0]
        sub_ood = df_loc[(df_loc["geometry"] == gn) & (df_loc["protocol"] == pr) & (df_loc["diam_mm"] == 30.0) &
                         (df_loc["proj_mode"] == "J_pos_plus_zprop") & (df_loc["pathology"] == "hem_clot_yang16_cd_wmscaled") &
                         (df_loc["classifier"] == "matched_filter") & (df_loc["eval_cond"] == "OOD_D2_tang025") & (df_loc["snr_base_dB"] == 75.0)].iloc[0]
        print(f"  {gn} {pr:14s}: erank={gs['shannon_eff_rank']:.2f} cond={gs['cond_s1_s8']:.2f} "
              f"maxCos={gs['max_offdiag_cos']:.3f} antiCos={gs['antipodal_180deg_cos_mean']:.3f} minEuc={gs['min_euclid_rel']:.3f} | "
              f"ID@75dB S8={sub75['acc_sec8']:.3f}(±1:{sub75['acc_sec8_pm1']:.3f},Q4:{sub75['acc_quad4']:.3f}) | "
              f"OOD_D2 S8={sub_ood['acc_sec8']:.3f}(±1:{sub_ood['acc_sec8_pm1']:.3f})", flush=True)

    print(f"\nEXP B DONE in {time.perf_counter()-t0:.1f}s | new_solves={n_solves} | fallbacks={n_fallbacks} | max_res={max_rel_res:.2e}", flush=True)


if __name__ == "__main__":
    main()
