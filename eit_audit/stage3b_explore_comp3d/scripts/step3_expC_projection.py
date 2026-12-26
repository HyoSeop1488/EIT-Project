#!/usr/bin/env python3
"""Step 3 — Exp C: First-Order Nuisance-Subspace Projection (P_perp) — NONLINEAR Validation!

Constructs D1 yang_z baseline Jacobians J_pos (tangential 16 + axial 16) and J_z (16 prop / 32 indep)
in real-stacked [Re; Im] space R^{2M} so real parameter perturbations (dtheta, dz_ax, delta_z) are
projected out with minimal loss of orthogonal signal (P_perp = I - Q Q^T).

ANTI-CIRCULARITY:
  Evaluates P_perp strictly on TRUE nonlinear 3D perturbed solves:
    - 3 random draws each for tangential ±0.25°, ±0.50°, axial ±0.5 mm, ±1.0 mm
    - 1 nonlinear mismatch draw at ±1.50° tangential
    - nonlinear contact faults (0.5x sweat, 1-el 5x 100k only, 1-el 5x both)
    - D2 spongiosa-mismatched healthy frame (calibrated with D1 c_i!)
    - 20/30 mm nonlinear lesion solves (hemorrhage_clotted, glioblastoma_disp, vasogenic_edema)
      at center, front, left_Y+!
  Also logs complex-linear P_perp = I - Q Q^H vs real-stacked I - Q Q^T diagnostic.

Saves:
  results/expC_nuisance_projection.csv
  results/expC_lesion_retention.csv
  results/expC_real_vs_complex_proj_check.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import comp3d_common as cc  # noqa: E402

SEED = 42
N_NL_DRAWS = 3
PROT_C = ("adj_d1", "skip5_d6", "opp_unique_d8")

# Physical scaling weights for balanced variance-ordered SVD across heterogeneous units
SIG_THETA = np.deg2rad(0.25)   # rad
SIG_AXIAL = 0.5                # mm
SIG_ZL_REL = 0.05              # 5% relative z_l perturbation


def to_real(v: np.ndarray) -> np.ndarray:
    return np.concatenate([np.real(v), np.imag(v)], axis=0)


def mat_to_real(J_cols: np.ndarray) -> np.ndarray:
    """Stack complex matrix (M, K) into real matrix (2M, K)."""
    return np.vstack([np.real(J_cols), np.imag(J_cols)])


def make_ortho_basis_real(M_real: np.ndarray, rank: int | None = None) -> np.ndarray:
    U, s, _ = np.linalg.svd(M_real, full_matrices=False)
    if rank is not None:
        r = min(int(rank), U.shape[1])
        return U[:, :r]
    # Keep numerical rank above 1e-10 * s_max
    r = int(np.sum(s > 1e-10 * max(float(s[0]), 1e-30)))
    return U[:, :r]


def proj_perp_norm_real(Q: np.ndarray, v_cplx: np.ndarray) -> float:
    y = to_real(v_cplx)
    if Q.shape[1] == 0:
        return float(np.linalg.norm(y))
    y_p = y - Q @ (Q.T @ y)
    return float(np.linalg.norm(y_p))


def main():
    t0 = time.perf_counter()
    grid, diel, locs2 = cc.load_grid_and_diel()
    bases = cc.load_or_build_baselines(grid, diel, need_extra=True)
    protos = cc.build_protocols(cc.PROT_ALL)
    lesion_store = dict(np.load(cc.CACHE_DIR / "_cache_comp3d_lesions.npz"))
    fault_store = dict(np.load(cc.CACHE_DIR / "_cache_comp3d_faults.npz"))

    # Use EXACT same RNG sequence as Exp A so draw #0 matches cached nlchk_* solves!
    rng = np.random.default_rng(SEED)
    draws_t = rng.uniform(-1.0, 1.0, size=(40, 16))
    _draws_t_async = rng.uniform(-1.0, 1.0, size=(40, 16))
    draws_z = rng.uniform(-1.0, 1.0, size=(40, 16))

    # Cache extra nonlinear draws (#1, #2, plus ±1.50° draw #0) in gitignored downloads dir
    nl_cache_path = cc.CACHE_DIR / "_cache_comp3d_nl_draws.npz"
    nl_store = dict(np.load(nl_cache_path)) if nl_cache_path.exists() else {}
    nl_dirty = False
    warmed = False

    def _get_nl_draw(gn, jtype, lvl, di):
        nonlocal nl_dirty, warmed
        # Reuse draw #0 from Exp A cache when present
        k_expA_1 = f"nlchk_{gn}_{jtype}_{lvl}_d{di}_U1"
        k_expA_2 = f"nlchk_{gn}_{jtype}_{lvl}_d{di}_U2"
        if k_expA_1 in fault_store and k_expA_2 in fault_store:
            return fault_store[k_expA_1], fault_store[k_expA_2]
        k1 = f"nl_{gn}_{jtype}_{lvl}_d{di}_U1"
        k2 = f"nl_{gn}_{jtype}_{lvl}_d{di}_U2"
        if k1 in nl_store and k2 in nl_store:
            return nl_store[k1], nl_store[k2]
        b = bases[(gn, "D1", "yang_z")]
        th0, zs0, _ = cc.make_geom_coords(gn)
        if jtype == "tangential":
            dth = np.deg2rad(lvl) * draws_t[di]
            dz = np.zeros(16)
        else:
            dth = np.zeros(16)
            dz = lvl * draws_z[di]
        pj, _ = cc.build_smooth_electrodes(grid, th0 + dth, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
        if not warmed:
            cc.warmup_solver(grid, b["gam1"], pj, b["z1"])
            warmed = True
        A1 = cc.assemble_fvm_cem_complex(grid, b["gam1"], pj, b["z1"])
        U1, _, st1 = cc.solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=cc.OMEGA, x0_mat=b["X1"], rtol=cc.RTOL)
        A2 = cc.assemble_fvm_cem_complex(grid, b["gam2"], pj, b["z2"])
        U2, _, st2 = cc.solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=cc.OMEGA, x0_mat=b["X2"], rtol=cc.RTOL)
        assert st1["max_rel_res"] <= 1e-9 and st2["max_rel_res"] <= 1e-9
        nl_store[k1], nl_store[k2] = U1, U2
        nl_dirty = True
        print(f"  [NL solve {gn:3s} {jtype:10s} ±{lvl} d{di}] f1={st1['solve_time_s']:.1f}s f2={st2['solve_time_s']:.1f}s", flush=True)
        return U1, U2

    print("=== EXP C: GENERATING/LOADING NONLINEAR JITTER DRAWS (n=3 per level + ±1.50° mismatch) ===", flush=True)
    nl_cases_by_geom = {}
    for gn in cc.GEOMS:
        cases_g = {}
        # 3 nonlinear draws for core perturbations
        for jtype, lvl, tag in [
            ("tangential", 0.25, "nl_tang_0.25"),
            ("tangential", 0.50, "nl_tang_0.50"),
            ("axial", 0.5, "nl_axial_0.5"),
            ("axial", 1.0, "nl_axial_1.0"),
        ]:
            cases_g[tag] = [_get_nl_draw(gn, jtype, lvl, di) for di in range(N_NL_DRAWS)]
        # Nonlinear mismatch draw ±1.50°
        cases_g["nl_tang_1.50_mm"] = [_get_nl_draw(gn, "tangential", 1.50, 0)]
        # Nonlinear contact faults (already cached!)
        cases_g["unif_0.5x_sweat"] = [(fault_store[f"fault_{gn}_unif_0.5x_sweat_U1"], fault_store[f"fault_{gn}_unif_0.5x_sweat_U2"])]
        cases_g["1el_5x_100k_only"] = [(fault_store[f"fault_{gn}_1el_5x_100k_only_U1"], fault_store[f"fault_{gn}_1el_5x_100k_only_U2"])]
        cases_g["1el_5x_both_freq"] = [(fault_store[f"fault_{gn}_1el_5x_both_freq_U1"], fault_store[f"fault_{gn}_1el_5x_both_freq_U2"])]
        # D2 spongiosa mismatch (healthy D2 frame calibrated with D1!)
        b2 = bases[(gn, "D2", "yang_z")]
        cases_g["D2_spongiosa_mm"] = [(b2["U1"], b2["U2"])]
        nl_cases_by_geom[gn] = cases_g
        if nl_dirty:
            np.savez(nl_cache_path, **nl_store)
            nl_dirty = False

    # Build projectors & evaluate both artifact suppression and lesion retention
    proj_rows = []
    les_rows = []
    real_vs_cplx_diag = {}

    diams = (20, 30)
    locs = ("center", "front", "left_Y+")
    paths = ("hemorrhage_clotted", "glioblastoma_disp", "vasogenic_edema")

    for gn in cc.GEOMS:
        th0, zs0, _ = cc.make_geom_coords(gn)
        b = bases[(gn, "D1", "yang_z")]
        v1_b = cc.extract_all_protocols(b["U1"], protos)
        v2_b = cc.extract_all_protocols(b["U2"], protos)
        n2_b = {p: float(np.linalg.norm(v2_b[p])) for p in PROT_C}
        c_b = {p: v2_b[p] / v1_b[p] for p in PROT_C}

        J1_th, J1_ax, J1_zl = cc.build_adjoint_jacobians_all(grid, b["gam1"], b["X1"], th0, zs0, b["z1"], diel["a_elec_m2"])
        J2_th, J2_ax, J2_zl = cc.build_adjoint_jacobians_all(grid, b["gam2"], b["X2"], th0, zs0, b["z2"], diel["a_elec_m2"])

        real_vs_cplx_diag[gn] = {}
        for p in PROT_C:
            # Protocol-space Jacobians (M, 16) complex
            Jv1_th = np.column_stack([cc.extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)])
            Jv2_th = np.column_stack([cc.extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)])
            Jv1_ax = np.column_stack([cc.extract_all_protocols(J1_ax[l], {p: protos[p]})[p] for l in range(16)])
            Jv2_ax = np.column_stack([cc.extract_all_protocols(J2_ax[l], {p: protos[p]})[p] for l in range(16)])
            Jv1_zr = np.column_stack([cc.extract_all_protocols(J1_zl[l], {p: protos[p]})[p] * b["z1"] for l in range(16)])
            Jv2_zr = np.column_stack([cc.extract_all_protocols(J2_zl[l], {p: protos[p]})[p] * b["z2"] for l in range(16)])

            # fdC nuisance columns (complex M x 16 each)
            cb = c_b[p][:, None]
            F_th = (Jv2_th - cb * Jv1_th) * SIG_THETA
            F_ax = (Jv2_ax - cb * Jv1_ax) * SIG_AXIAL
            F_zp = (Jv2_zr - cb * Jv1_zr) * SIG_ZL_REL
            F_z1 = (-cb * Jv1_zr) * SIG_ZL_REL
            F_z2 = Jv2_zr * SIG_ZL_REL

            # td@100k nuisance columns (complex M x 16 each)
            T_th = Jv2_th * SIG_THETA
            T_ax = Jv2_ax * SIG_AXIAL
            T_z = Jv2_zr * SIG_ZL_REL

            # Real-stacked [Re; Im] matrices
            F_th_r = mat_to_real(F_th)
            F_ax_r = mat_to_real(F_ax)
            F_pos_r = np.hstack([F_th_r, F_ax_r])
            F_zp_r = mat_to_real(F_zp)
            F_zi_r = np.hstack([mat_to_real(F_z1), mat_to_real(F_z2)])
            F_all_prop_r = np.hstack([F_pos_r, F_zp_r])        # 48 real cols
            F_all_ind_r = np.hstack([F_pos_r, F_zi_r])         # 64 real cols

            T_th_r = mat_to_real(T_th)
            T_ax_r = mat_to_real(T_ax)
            T_pos_r = np.hstack([T_th_r, T_ax_r])
            T_z_r = mat_to_real(T_z)
            T_all_r = np.hstack([T_pos_r, T_z_r])              # 48 real cols

            # Projector dictionary: name -> (Q_fdC, Q_td100, eff_r_fdC, eff_r_td100)
            empty_Q = np.zeros((2 * len(v2_b[p]), 0), dtype=np.float64)
            proj_defs = [
                ("none",               empty_Q,                               empty_Q),
                ("J_z_prop_r16",       make_ortho_basis_real(F_zp_r),         make_ortho_basis_real(T_z_r)),
                ("J_z_indep_r32",      make_ortho_basis_real(F_zi_r),         make_ortho_basis_real(T_z_r)),
                ("J_tang_only_r16",    make_ortho_basis_real(F_th_r),         make_ortho_basis_real(T_th_r)),
                ("J_pos_all_r32",      make_ortho_basis_real(F_pos_r),        make_ortho_basis_real(T_pos_r)),
                ("J_pos_plus_zprop",   make_ortho_basis_real(F_all_prop_r),   make_ortho_basis_real(T_all_r)),
                ("J_pos_plus_z_r8",    make_ortho_basis_real(F_all_ind_r, 8), make_ortho_basis_real(T_all_r, 8)),
                ("J_pos_plus_z_r16",   make_ortho_basis_real(F_all_ind_r, 16), make_ortho_basis_real(T_all_r, 16)),
                ("J_pos_plus_z_r24",   make_ortho_basis_real(F_all_ind_r, 24), make_ortho_basis_real(T_all_r, 24)),
                ("J_pos_plus_z_r32",   make_ortho_basis_real(F_all_ind_r, 32), make_ortho_basis_real(T_all_r, 32)),
                ("J_pos_plus_z_r48",   make_ortho_basis_real(F_all_ind_r, 48), make_ortho_basis_real(T_all_r, 48)),
            ]

            # Real-stacked vs Complex-linear projector diagnostic (on 30mm hem_clot ctr, J_pos_all)
            U1_hc = lesion_store[f"{gn}_30_center_hemorrhage_clotted_U1"]
            U2_hc = lesion_store[f"{gn}_30_center_hemorrhage_clotted_U2"]
            v1_hc = cc.extract_all_protocols(U1_hc, {p: protos[p]})[p]
            v2_hc = cc.extract_all_protocols(U2_hc, {p: protos[p]})[p]
            d_hc = cc.calibrate_ci_complex(v1_hc, v2_hc, v1_b[p], v2_b[p])["ddv_fd_c"]
            Q_r = make_ortho_basis_real(F_pos_r)
            U_c, _, _ = np.linalg.svd(np.hstack([F_th, F_ax]), full_matrices=False)
            Q_c = U_c[:, :32]
            ret_real = 100.0 * proj_perp_norm_real(Q_r, d_hc) / float(np.linalg.norm(d_hc))
            ret_cplx = 100.0 * float(np.linalg.norm(d_hc - Q_c @ (Q_c.conj().T @ d_hc))) / float(np.linalg.norm(d_hc))
            real_vs_cplx_diag[gn][p] = {
                "hem30_ctr_ret_real_stacked_pct": ret_real,
                "hem30_ctr_ret_complex_herm_pct": ret_cplx,
                "real_dim": int(2 * len(v2_b[p])),
                "rank_real_proj": int(Q_r.shape[1]),
                "rank_cplx_proj_equiv_real_dims": int(2 * Q_c.shape[1]),
            }

            # Evaluate lesion retention across ALL 20/30 mm x (ctr, front, left_Y+) x (hem_clot, GBM_disp, edema)
            les_vecs = {}
            for diam in diams:
                for loc in locs:
                    for pn in paths:
                        U1l = lesion_store[f"{gn}_{diam}_{loc}_{pn}_U1"]
                        U2l = lesion_store[f"{gn}_{diam}_{loc}_{pn}_U2"]
                        v1l = cc.extract_all_protocols(U1l, {p: protos[p]})[p]
                        v2l = cc.extract_all_protocols(U2l, {p: protos[p]})[p]
                        ddv_c = cc.calibrate_ci_complex(v1l, v2l, v1_b[p], v2_b[p])["ddv_fd_c"]
                        dv2 = v2l - v2_b[p]
                        les_vecs[(diam, loc, pn)] = (ddv_c, dv2)

            # Evaluate nonlinear perturbation residuals
            pert_vecs = {}
            for tag, pair_list in nl_cases_by_geom[gn].items():
                lst_f, lst_t = [], []
                for U1p, U2p in pair_list:
                    v1p = cc.extract_all_protocols(U1p, {p: protos[p]})[p]
                    v2p = cc.extract_all_protocols(U2p, {p: protos[p]})[p]
                    lst_f.append(cc.calibrate_ci_complex(v1p, v2p, v1_b[p], v2_b[p])["ddv_fd_c"])
                    lst_t.append(v2p - v2_b[p])
                pert_vecs[tag] = (lst_f, lst_t)

            # Precompute raw baseline norms for ratios
            raw_art_fdc = {tag: float(np.median([100.0 * np.linalg.norm(v) / n2_b[p] for v in pert_vecs[tag][0]])) for tag in pert_vecs}
            raw_art_td = {tag: float(np.median([100.0 * np.linalg.norm(v) / n2_b[p] for v in pert_vecs[tag][1]])) for tag in pert_vecs}

            for pname_proj, Qf, Qt in proj_defs:
                r_f, r_t = int(Qf.shape[1]), int(Qt.shape[1])

                # Lesion retention table
                sig_p_fdc, sig_p_td = {}, {}
                for (diam, loc, pn), (ddv_c, dv2) in les_vecs.items():
                    raw_f_pct = 100.0 * float(np.linalg.norm(ddv_c)) / n2_b[p]
                    raw_t_pct = 100.0 * float(np.linalg.norm(dv2)) / n2_b[p]
                    prj_f_pct = 100.0 * proj_perp_norm_real(Qf, ddv_c) / n2_b[p]
                    prj_t_pct = 100.0 * proj_perp_norm_real(Qt, dv2) / n2_b[p]
                    ret_f = 100.0 * prj_f_pct / max(raw_f_pct, 1e-15)
                    ret_t = 100.0 * prj_t_pct / max(raw_t_pct, 1e-15)
                    sig_p_fdc[(diam, loc, pn)] = prj_f_pct
                    sig_p_td[(diam, loc, pn)] = prj_t_pct
                    snr_raw = -20.0 * np.log10(max(raw_f_pct / 100.0, 1e-15))
                    snr_prj = -20.0 * np.log10(max(prj_f_pct / 100.0, 1e-15))
                    les_rows.append({
                        "geometry": gn, "protocol": p, "proj_mode": pname_proj, "rank_fdC": r_f, "rank_td100": r_t,
                        "diam_mm": diam, "location": loc, "pathology": pn,
                        "clean_fdC_pct": raw_f_pct, "proj_fdC_pct": prj_f_pct, "ret_fdC_pct": ret_f,
                        "clean_td100_pct": raw_t_pct, "proj_td100_pct": prj_t_pct, "ret_td100_pct": ret_t,
                        "snr_raw_0db_dB": snr_raw, "snr_proj_0db_dB": snr_prj, "snr_penalty_dB": snr_prj - snr_raw,
                    })

                # Nonlinear perturbation + projected SAR table
                for tag, (lst_f, lst_t) in pert_vecs.items():
                    pf_vals = [100.0 * proj_perp_norm_real(Qf, v) / n2_b[p] for v in lst_f]
                    pt_vals = [100.0 * proj_perp_norm_real(Qt, v) / n2_b[p] for v in lst_t]
                    med_pf = float(np.median(pf_vals))
                    med_pt = float(np.median(pt_vals))
                    h30c = sig_p_fdc[(30, "center", "hemorrhage_clotted")]
                    h30f = sig_p_fdc[(30, "front", "hemorrhage_clotted")]
                    g30c = sig_p_fdc[(30, "center", "glioblastoma_disp")]
                    g30f = sig_p_fdc[(30, "front", "glioblastoma_disp")]
                    h20c = sig_p_fdc[(20, "center", "hemorrhage_clotted")]
                    g20c = sig_p_fdc[(20, "center", "glioblastoma_disp")]
                    h30c_t = sig_p_td[(30, "center", "hemorrhage_clotted")]
                    g30c_t = sig_p_td[(30, "center", "glioblastoma_disp")]
                    proj_rows.append({
                        "geometry": gn, "protocol": p, "proj_mode": pname_proj, "rank_fdC": r_f, "rank_td100": r_t,
                        "condition": tag, "n_nl_draws": len(lst_f),
                        "raw_fdC_pct": raw_art_fdc[tag], "proj_fdC_pct": med_pf,
                        "suppress_fdC": raw_art_fdc[tag] / max(med_pf, 1e-15),
                        "raw_td100_pct": raw_art_td[tag], "proj_td100_pct": med_pt,
                        "suppress_td100": raw_art_td[tag] / max(med_pt, 1e-15),
                        "sig_proj_hem30_ctr_pct": h30c, "sig_proj_gbm30_ctr_pct": g30c,
                        "sar_fdC_hem30_ctr": h30c / max(med_pf, 1e-15),
                        "sar_fdC_hem30_frt": h30f / max(med_pf, 1e-15),
                        "sar_fdC_gbm30_ctr": g30c / max(med_pf, 1e-15),
                        "sar_fdC_gbm30_frt": g30f / max(med_pf, 1e-15),
                        "sar_fdC_hem20_ctr": h20c / max(med_pf, 1e-15),
                        "sar_fdC_gbm20_ctr": g20c / max(med_pf, 1e-15),
                        "sar_td100_hem30_ctr": h30c_t / max(med_pt, 1e-15),
                        "sar_td100_gbm30_ctr": g30c_t / max(med_pt, 1e-15),
                        "crosses_sar1_h30c": bool((h30c / max(med_pf, 1e-15)) > 1.0),
                        "crosses_sar3_h30c": bool((h30c / max(med_pf, 1e-15)) > 3.0),
                    })

    df_p = pd.DataFrame(proj_rows)
    df_l = pd.DataFrame(les_rows)
    df_p.to_csv(cc.RES_DIR / "expC_nuisance_projection.csv", index=False)
    df_l.to_csv(cc.RES_DIR / "expC_lesion_retention.csv", index=False)
    (cc.RES_DIR / "expC_real_vs_complex_proj_check.json").write_text(json.dumps(real_vs_cplx_diag, indent=2))

    print("\n=== REAL-STACKED vs COMPLEX-HERMITIAN P_perp RETENTION (30mm hem_clot ctr, J_pos_all) ===", flush=True)
    for gn in cc.GEOMS:
        for p in PROT_C:
            d = real_vs_cplx_diag[gn][p]
            print(f"  {gn:3s} {p:14s}: real_stacked(r={d['rank_real_proj']})={d['hem30_ctr_ret_real_stacked_pct']:5.1f}% vs cplx_herm(2r={d['rank_cplx_proj_equiv_real_dims']})={d['hem30_ctr_ret_complex_herm_pct']:5.1f}%")

    print("\n=== EXP C KEY NONLINEAR PROJECTION SUMMARY (nl_tang_0.25 & nl_axial_0.5 & D2_spongiosa_mm) ===", flush=True)
    for tag in ("nl_tang_0.25", "nl_axial_0.5", "unif_0.5x_sweat", "D2_spongiosa_mm", "nl_tang_1.50_mm"):
        print(f"\n  Condition: {tag}")
        sub = df_p[(df_p["condition"] == tag) & (df_p["proj_mode"].isin(["none", "J_pos_all_r32", "J_pos_plus_zprop", "J_pos_plus_z_r32", "J_pos_plus_z_r48"]))]
        for _, r in sub[sub["protocol"] == "skip5_d6"].iterrows():
            print(
                f"    {r['geometry']:3s} skip5 {r['proj_mode']:18s} (r={r['rank_fdC']:2d}): "
                f"fdC={r['proj_fdC_pct']:.5f}% (supp={r['suppress_fdC']:6.1f}x) | "
                f"SAR_h30c={r['sar_fdC_hem30_ctr']:6.2f} SAR_g30c={r['sar_fdC_gbm30_ctr']:6.2f} | "
                f"SAR_td_h30c={r['sar_td100_hem30_ctr']:6.2f}"
            )
    print(f"\nEXP C DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
