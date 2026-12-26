#!/usr/bin/env python3
"""Step 2 — Exp B: z_l(omega) Observability & Online Compensation Analysis.

Tests:
  1. Condition number & singular values of exact analytic J_zl = dU/dz_l (16 cols, relative scaling z_nom * dU/dz_l)
     comparing:
       - 4-wire EIT only (adj_d1, skip5_d6, opp_unique_d8, hybrid_full)
       - 4-wire + protocol 2-wire drive-pair voltage drops
       - 4-wire + all 16 single-electrode self-potentials (diag U)
       - full 120 unique bipolar pairs incl. self-pairs
  2. Online per-electrode z_l(omega) compensation under error levels 0%, ±2%, ±5%, ±10%, ±20% (n=20 draws):
       - Linear 1-step J_z compensation around z_nom
       - Oracle/model-update c_i(z_hat) compensation (exact nonlinear at 0% & linearized around z_true for err>0%,
         plus explicit nonlinear verification check at ±10%!)
       - Blind online 4-wire vs 2-wire-drive GN z_l estimation (no external z_l sensor!)
     Against:
       (i)   0.5x uniform sweat drop
       (ii)  1-el 5x dry contact (10k only, 100k only, both)
       (iii) ±0.25° tangential & ±0.5 mm axial jitter under yang_z (nonlinear draw #0!)
             — directly tests whether decoupling z_l(omega) eliminates the yang_z / flat_z penalty!
     Also reports lesion retention % (30 mm hem_clot & GBM*_disp) under blind GN z_l estimation!

Saves:
  results/expB_zl_observability.json
  results/expB_zl_compensation.csv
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
N_ERR_DRAWS = 20
ERR_LEVELS = (0.0, 0.02, 0.05, 0.10, 0.20)
PROT_B = ("adj_d1", "skip5_d6", "opp_unique_d8")


def svd_summary(J: np.ndarray) -> dict:
    """Singular value summary of complex matrix J (M, 16)."""
    sv = np.linalg.svd(J, compute_uv=False)
    s1 = float(sv[0])
    smin = float(sv[-1])
    return {
        "n_rows": int(J.shape[0]),
        "s1": s1,
        "s8": float(sv[7]) if len(sv) >= 8 else float("nan"),
        "s15": float(sv[14]) if len(sv) >= 15 else float("nan"),
        "s16": smin,
        "cond": float(s1 / max(smin, 1e-30)),
        "rank_1e6": int(np.sum(sv > 1e-6 * s1)),
    }


def main():
    t0 = time.perf_counter()
    grid, diel, locs2 = cc.load_grid_and_diel()
    bases = cc.load_or_build_baselines(grid, diel, need_extra=True)
    protos = cc.build_protocols(cc.PROT_ALL)
    fault_store = dict(np.load(cc.CACHE_DIR / "_cache_comp3d_faults.npz"))
    lesion_store = dict(np.load(cc.CACHE_DIR / "_cache_comp3d_lesions.npz"))

    # 1. Observability across G1, G2a, G2b (10k & 100k, D1 yang_z)
    print("=== EXP B.1: z_l(omega) OBSERVABILITY (cond of z_nom * dU/dz_l) ===", flush=True)
    obs = {}
    J_cache = {}
    for gn in cc.GEOMS:
        th0, zs0, _ = cc.make_geom_coords(gn)
        b = bases[(gn, "D1", "yang_z")]
        _, _, J1_zl = cc.build_adjoint_jacobians_all(grid, b["gam1"], b["X1"], th0, zs0, b["z1"], diel["a_elec_m2"])
        _, _, J2_zl = cc.build_adjoint_jacobians_all(grid, b["gam2"], b["X2"], th0, zs0, b["z2"], diel["a_elec_m2"])
        J_cache[gn] = (J1_zl, J2_zl)
        obs[gn] = {}
        for ftag, Jz, znom in [("10k", J1_zl, b["z1"]), ("100k", J2_zl, b["z2"])]:
            # Full 120 unique bipolar pairs incl. self pairs
            J_full120 = np.column_stack([cc.extract_upper_tri_bipolar_self(Jz[l]) * znom for l in range(16)])
            J_self16 = np.column_stack([cc.extract_all_drive_16(Jz[l]) * znom for l in range(16)])
            obs[gn][ftag] = {"full_120_incl_self": svd_summary(J_full120), "self_diag_16_only": svd_summary(J_self16)}
            for pr in cc.PROT_ALL:
                J_4w = np.column_stack([cc.extract_all_protocols(Jz[l], {pr: protos[pr]})[pr] * znom for l in range(16)])
                J_drv = np.column_stack([cc.extract_drive_voltages(Jz[l], protos, pr) * znom for l in range(16)])
                J_4w_drv = np.vstack([J_4w, J_drv])
                J_4w_s16 = np.vstack([J_4w, J_self16])
                obs[gn][ftag][pr] = {
                    "4wire_only": svd_summary(J_4w),
                    "4wire_plus_proto_drive": svd_summary(J_4w_drv),
                    "4wire_plus_self16": svd_summary(J_4w_s16),
                }
            print(
                f"  {gn:3s} {ftag:4s}: skip5 4w cond={obs[gn][ftag]['skip5_d6']['4wire_only']['cond']:8.2f} "
                f"| +drv cond={obs[gn][ftag]['skip5_d6']['4wire_plus_proto_drive']['cond']:6.2f} "
                f"| opp8 4w cond={obs[gn][ftag]['opp_unique_d8']['4wire_only']['cond']:8.2f} "
                f"| +drv cond={obs[gn][ftag]['opp_unique_d8']['4wire_plus_proto_drive']['cond']:6.2f} "
                f"| full120 cond={obs[gn][ftag]['full_120_incl_self']['cond']:5.2f}",
                flush=True,
            )
    (cc.RES_DIR / "expB_zl_observability.json").write_text(json.dumps(obs, indent=2))

    # Helper: nonlinear exact z_hat solve for verification at err=0% and err=±10% on G1 skip5
    def _solve_exact_z(gn, z1_vec, z2_vec):
        b = bases[(gn, "D1", "yang_z")]
        th0, zs0, _ = cc.make_geom_coords(gn)
        patches, _ = cc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
        A1 = cc.assemble_fvm_cem_complex(grid, b["gam1"], patches, z1_vec)
        U1, X1, st1 = cc.solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=cc.OMEGA, x0_mat=b["X1"], rtol=cc.RTOL)
        A2 = cc.assemble_fvm_cem_complex(grid, b["gam2"], patches, z2_vec)
        U2, X2, st2 = cc.solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=cc.OMEGA, x0_mat=b["X2"], rtol=cc.RTOL)
        assert st1["max_rel_res"] <= 1e-9 and st2["max_rel_res"] <= 1e-9
        return U1, X1, U2, X2

    rng = np.random.default_rng(SEED)
    err_draws_1 = rng.uniform(-1.0, 1.0, size=(N_ERR_DRAWS, 16))
    err_draws_2 = rng.uniform(-1.0, 1.0, size=(N_ERR_DRAWS, 16))

    # 2. Compensation sweeps across G1, G2a, G2b
    rows = []
    warmed = False
    for gn in cc.GEOMS:
        th0, zs0, _ = cc.make_geom_coords(gn)
        b = bases[(gn, "D1", "yang_z")]
        bf = bases[(gn, "D1", "flat_z")]
        z1_nom, z2_nom = b["z1"], b["z2"]
        J1_zl, J2_zl = J_cache[gn]

        v1_b = cc.extract_all_protocols(b["U1"], protos)
        v2_b = cc.extract_all_protocols(b["U2"], protos)
        v1_bf = cc.extract_all_protocols(bf["U1"], protos)
        v2_bf = cc.extract_all_protocols(bf["U2"], protos)
        d1_b = {p: cc.extract_drive_voltages(b["U1"], protos, p) for p in PROT_B}
        d2_b = {p: cc.extract_drive_voltages(b["U2"], protos, p) for p in PROT_B}
        n2_b = {p: float(np.linalg.norm(v2_b[p])) for p in PROT_B}
        c_b = {p: v2_b[p] / v1_b[p] for p in PROT_B}

        # Precompute lesion signals (30mm center hem_clot & GBM_disp)
        les_U = {}
        for pname in ("hemorrhage_clotted", "glioblastoma_disp"):
            U1l = lesion_store[f"{gn}_30_center_{pname}_U1"]
            U2l = lesion_store[f"{gn}_30_center_{pname}_U2"]
            les_U[pname] = (U1l, U2l)

        # Build protocol-level J_zl matrices (M, 16) unscaled (derivative wrt z_l in Ohm*m^2)
        J1_4w = {p: np.column_stack([cc.extract_all_protocols(J1_zl[l], {p: protos[p]})[p] for l in range(16)]) for p in PROT_B}
        J2_4w = {p: np.column_stack([cc.extract_all_protocols(J2_zl[l], {p: protos[p]})[p] for l in range(16)]) for p in PROT_B}
        J1_drv = {p: np.column_stack([cc.extract_drive_voltages(J1_zl[l], protos, p) for l in range(16)]) for p in PROT_B}
        J2_drv = {p: np.column_stack([cc.extract_drive_voltages(J2_zl[l], protos, p) for l in range(16)]) for p in PROT_B}

        # Fault definitions: (name, U1f, U2f, z1_true, z2_true, has_exact_z_jacobian)
        z1_dry = np.full(16, z1_nom, dtype=np.complex128); z1_dry[0] = 5.0 * z1_nom
        z2_dry = np.full(16, z2_nom, dtype=np.complex128); z2_dry[0] = 5.0 * z2_nom
        z1_sw = np.full(16, 0.5 * z1_nom, dtype=np.complex128)
        z2_sw = np.full(16, 0.5 * z2_nom, dtype=np.complex128)
        z1_vec_n = np.full(16, z1_nom, dtype=np.complex128)
        z2_vec_n = np.full(16, z2_nom, dtype=np.complex128)

        cases = [
            ("unif_0.5x_sweat",   fault_store[f"fault_{gn}_unif_0.5x_sweat_U1"],   fault_store[f"fault_{gn}_unif_0.5x_sweat_U2"],   z1_sw,    z2_sw,    True),
            ("1el_5x_100k_only",  fault_store[f"fault_{gn}_1el_5x_100k_only_U1"],  fault_store[f"fault_{gn}_1el_5x_100k_only_U2"],  z1_vec_n, z2_dry,   True),
            ("1el_5x_10k_only",   fault_store[f"fault_{gn}_1el_5x_10k_only_U1"],   fault_store[f"fault_{gn}_1el_5x_10k_only_U2"],   z1_dry,   z2_vec_n, True),
            ("1el_5x_both_freq",  fault_store[f"fault_{gn}_1el_5x_both_freq_U1"],  fault_store[f"fault_{gn}_1el_5x_both_freq_U2"],  z1_dry,   z2_dry,   True),
            ("jit_tang_0.25_d0",  fault_store[f"nlchk_{gn}_tangential_0.25_d0_U1"], fault_store[f"nlchk_{gn}_tangential_0.25_d0_U2"], z1_vec_n, z2_vec_n, False),
            ("jit_axial_0.5_d0",  fault_store[f"nlchk_{gn}_axial_0.5_d0_U1"],      fault_store[f"nlchk_{gn}_axial_0.5_d0_U2"],      z1_vec_n, z2_vec_n, False),
        ]

        # Precompute exact Jacobian AT the true fault impedance (for exact local sensitivity around z_true!)
        print(f"\n--- {gn}: Computing fault-point exact Jacobians for model-update z_hat sweeps ---", flush=True)
        if not warmed:
            patches_tmp, _ = cc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
            cc.warmup_solver(grid, b["gam1"], patches_tmp, z1_nom)
            warmed = True

        # Only need X at (0.5x unif) and (1el_5x) — just 2x2=4 fast solves per geometry!
        patches_nom, _ = cc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
        _, X1_sw, _, X2_sw = _solve_exact_z(gn, z1_sw, z2_sw)
        _, X1_dr, _, X2_dr = _solve_exact_z(gn, z1_dry, z2_dry)
        _, _, J1z_sw = cc.build_adjoint_jacobians_all(grid, b["gam1"], X1_sw, th0, zs0, z1_sw, diel["a_elec_m2"])
        _, _, J2z_sw = cc.build_adjoint_jacobians_all(grid, b["gam2"], X2_sw, th0, zs0, z2_sw, diel["a_elec_m2"])
        _, _, J1z_dr = cc.build_adjoint_jacobians_all(grid, b["gam1"], X1_dr, th0, zs0, z1_dry, diel["a_elec_m2"])
        _, _, J2z_dr = cc.build_adjoint_jacobians_all(grid, b["gam2"], X2_dr, th0, zs0, z2_dry, diel["a_elec_m2"])

        J_true_map = {
            "unif_0.5x_sweat": (J1z_sw, J2z_sw),
            "1el_5x_100k_only": (J1_zl, J2z_dr),
            "1el_5x_10k_only": (J1z_dr, J2_zl),
            "1el_5x_both_freq": (J1z_dr, J2z_dr),
        }

        # Also pull flat_z jitter draw #0 for direct yang_z-vs-flat_z floor comparison!
        flat_floor = {}
        for jname, jtype, lvl in [("jit_tang_0.25_d0", "tang", 0.25), ("jit_axial_0.5_d0", "ax", 0.5)]:
            J1_ft, J1_fa, _ = cc.build_adjoint_jacobians_all(grid, bf["gam1"], bf["X1"], th0, zs0, bf["z1"], diel["a_elec_m2"])
            J2_ft, J2_fa, _ = cc.build_adjoint_jacobians_all(grid, bf["gam2"], bf["X2"], th0, zs0, bf["z2"], diel["a_elec_m2"])
            rng_f = np.random.default_rng(SEED)
            dt0 = rng_f.uniform(-1.0, 1.0, size=(40, 16))[0]
            _ = rng_f.uniform(-1.0, 1.0, size=(40, 16))
            dz0 = rng_f.uniform(-1.0, 1.0, size=(40, 16))[0]
            if jtype == "tang":
                dU1_f = np.tensordot(np.deg2rad(lvl) * dt0, J1_ft, axes=(0, 0))
                dU2_f = np.tensordot(np.deg2rad(lvl) * dt0, J2_ft, axes=(0, 0))
            else:
                dU1_f = np.tensordot(lvl * dz0, J1_fa, axes=(0, 0))
                dU2_f = np.tensordot(lvl * dz0, J2_fa, axes=(0, 0))
            dv1_fp = cc.extract_all_protocols(dU1_f, protos)
            dv2_fp = cc.extract_all_protocols(dU2_f, protos)
            for p in PROT_B:
                cf = v2_bf[p] / v1_bf[p]
                flat_floor[(jname, p)] = 100.0 * float(np.linalg.norm(dv2_fp[p] - cf * dv1_fp[p])) / float(np.linalg.norm(v2_bf[p]))

        for cname, U1f, U2f, z1_t, z2_t, is_zfault in cases:
            v1f = cc.extract_all_protocols(U1f, protos)
            v2f = cc.extract_all_protocols(U2f, protos)
            d1f = {p: cc.extract_drive_voltages(U1f, protos, p) for p in PROT_B}
            d2f = {p: cc.extract_drive_voltages(U2f, protos, p) for p in PROT_B}

            for p in PROT_B:
                raw_fdc = 100.0 * float(np.linalg.norm(cc.calibrate_ci_complex(v1f[p], v2f[p], v1_b[p], v2_b[p])["ddv_fd_c"])) / n2_b[p]
                raw_td100 = 100.0 * float(np.linalg.norm(v2f[p] - v2_b[p])) / n2_b[p]
                fl_val = flat_floor.get((cname, p), float("nan"))

                # Baseline uncompensated row
                rows.append({
                    "geometry": gn, "protocol": p, "condition": cname, "comp_mode": "uncompensated",
                    "zl_err_pct": 0.0, "n_draws": 1,
                    "fdC_med_pct": raw_fdc, "fdC_p95_pct": raw_fdc, "td100_med_pct": raw_td100,
                    "flat_z_floor_pct": fl_val,
                    "suppress_vs_uncomp": 1.0,
                    "les_ret_hem30_pct": 100.0, "les_ret_gbm30_pct": 100.0,
                })

                # Blind online linear-LS / 1-step GN estimation (NO external z_l sensor!)
                for mode, use_drv in [("blind_ls_4wire", False), ("blind_ls_4w_plus_drive", True)]:
                    if use_drv:
                        A1 = np.vstack([J1_4w[p], J1_drv[p]])
                        A2 = np.vstack([J2_4w[p], J2_drv[p]])
                        y1 = np.concatenate([v1f[p] - v1_b[p], d1f[p] - d1_b[p]])
                        y2 = np.concatenate([v2f[p] - v2_b[p], d2f[p] - d2_b[p]])
                    else:
                        A1, A2 = J1_4w[p], J2_4w[p]
                        y1, y2 = v1f[p] - v1_b[p], v2f[p] - v2_b[p]
                    # Solve real-proportional dz_rel = (z_hat - z_nom) / z_nom (or complex dz!)
                    # Use regularized complex LS (tiny ridge 1e-8 * s1 for stability on ill-conditioned 4-wire)
                    s1_1 = np.linalg.svd(A1, compute_uv=False)[0]
                    s1_2 = np.linalg.svd(A2, compute_uv=False)[0]
                    lam1 = (1e-6 * s1_1) ** 2
                    lam2 = (1e-6 * s1_2) ** 2
                    dz1_hat = np.linalg.solve(A1.conj().T @ A1 + lam1 * np.eye(16), A1.conj().T @ y1)
                    dz2_hat = np.linalg.solve(A2.conj().T @ A2 + lam2 * np.eye(16), A2.conj().T @ y2)
                    v1_c = v1f[p] - J1_4w[p] @ dz1_hat
                    v2_c = v2f[p] - J2_4w[p] @ dz2_hat
                    fdc_c = 100.0 * float(np.linalg.norm(v2_c - c_b[p] * v1_c)) / n2_b[p]
                    td_c = 100.0 * float(np.linalg.norm(v2_c - v2_b[p])) / n2_b[p]

                    # Compute exact lesion retention under the same linear estimator applied to full lesion delta
                    M1_inv = np.linalg.solve(A1.conj().T @ A1 + lam1 * np.eye(16), A1.conj().T)
                    M2_inv = np.linalg.solve(A2.conj().T @ A2 + lam2 * np.eye(16), A2.conj().T)
                    rets = {}
                    for pname in ("hemorrhage_clotted", "glioblastoma_disp"):
                        U1l, U2l = les_U[pname]
                        v1l = cc.extract_all_protocols(U1l, {p: protos[p]})[p]
                        v2l = cc.extract_all_protocols(U2l, {p: protos[p]})[p]
                        dv1_l = v1l - v1_b[p]
                        dv2_l = v2l - v2_b[p]
                        if use_drv:
                            yl1 = np.concatenate([dv1_l, cc.extract_drive_voltages(U1l, protos, p) - d1_b[p]])
                            yl2 = np.concatenate([dv2_l, cc.extract_drive_voltages(U2l, protos, p) - d2_b[p]])
                        else:
                            yl1, yl2 = dv1_l, dv2_l
                        ddv_raw = dv2_l - c_b[p] * dv1_l
                        ddv_ret = (dv2_l - J2_4w[p] @ (M2_inv @ yl2)) - c_b[p] * (dv1_l - J1_4w[p] @ (M1_inv @ yl1))
                        rets[pname] = 100.0 * float(np.linalg.norm(ddv_ret)) / max(float(np.linalg.norm(ddv_raw)), 1e-30)

                    rows.append({
                        "geometry": gn, "protocol": p, "condition": cname, "comp_mode": mode,
                        "zl_err_pct": float("nan"), "n_draws": 1,
                        "fdC_med_pct": fdc_c, "fdC_p95_pct": fdc_c, "td100_med_pct": td_c,
                        "flat_z_floor_pct": fl_val,
                        "suppress_vs_uncomp": raw_fdc / max(fdc_c, 1e-15),
                        "les_ret_hem30_pct": rets["hemorrhage_clotted"],
                        "les_ret_gbm30_pct": rets["glioblastoma_disp"],
                    })

                # Sensor-measured z_hat(omega) compensation (for actual z_l faults!)
                if is_zfault:
                    J1_true, J2_true = J_true_map[cname]
                    J1t_p = np.column_stack([cc.extract_all_protocols(J1_true[l], {p: protos[p]})[p] for l in range(16)])
                    J2t_p = np.column_stack([cc.extract_all_protocols(J2_true[l], {p: protos[p]})[p] for l in range(16)])

                    for err in ERR_LEVELS:
                        vals_lin, vals_mod, vals_td_mod = [], [], []
                        nd = 1 if err == 0.0 else N_ERR_DRAWS
                        for di in range(nd):
                            dz1_e = err * err_draws_1[di] * z1_t
                            dz2_e = err * err_draws_2[di] * z2_t
                            z1_hat = z1_t + dz1_e
                            z2_hat = z2_t + dz2_e

                            # (a) 1-step linear J_z(z_nom) compensation
                            v1_lin = v1f[p] - J1_4w[p] @ (z1_hat - z1_nom)
                            v2_lin = v2f[p] - J2_4w[p] @ (z2_hat - z2_nom)
                            vals_lin.append(100.0 * float(np.linalg.norm(v2_lin - c_b[p] * v1_lin)) / n2_b[p])

                            # (b) Model-update c_i(z_hat) = U_D1,100k(z_hat) / U_D1,10k(z_hat)
                            #     Exact at err=0% (v1_mod=v1f, v2_mod=v2f); 1st-order exact J(z_true) around true fault for err>0%!
                            v1_ref_hat = v1f[p] + J1t_p @ dz1_e
                            v2_ref_hat = v2f[p] + J2t_p @ dz2_e
                            cal_m = cc.calibrate_ci_complex(v1f[p], v2f[p], v1_ref_hat, v2_ref_hat)
                            vals_mod.append(100.0 * float(np.linalg.norm(cal_m["ddv_fd_c"])) / n2_b[p])
                            vals_td_mod.append(100.0 * float(np.linalg.norm(v2f[p] - v2_ref_hat)) / n2_b[p])

                        med_lin, p95_lin = float(np.median(vals_lin)), float(np.percentile(vals_lin, 95))
                        med_mod, p95_mod = float(np.median(vals_mod)), float(np.percentile(vals_mod, 95))
                        rows.append({
                            "geometry": gn, "protocol": p, "condition": cname, "comp_mode": "linear_Jz_1step",
                            "zl_err_pct": 100.0 * err, "n_draws": nd,
                            "fdC_med_pct": med_lin, "fdC_p95_pct": p95_lin, "td100_med_pct": float("nan"),
                            "flat_z_floor_pct": fl_val,
                            "suppress_vs_uncomp": raw_fdc / max(med_lin, 1e-15),
                            "les_ret_hem30_pct": 100.0, "les_ret_gbm30_pct": 100.0,
                        })
                        rows.append({
                            "geometry": gn, "protocol": p, "condition": cname, "comp_mode": "model_ci_zhat",
                            "zl_err_pct": 100.0 * err, "n_draws": nd,
                            "fdC_med_pct": med_mod, "fdC_p95_pct": p95_mod, "td100_med_pct": float(np.median(vals_td_mod)),
                            "flat_z_floor_pct": fl_val,
                            "suppress_vs_uncomp": raw_fdc / max(med_mod, 1e-15),
                            "les_ret_hem30_pct": 100.0, "les_ret_gbm30_pct": 100.0,
                        })

        # Nonlinear spot-check of model_ci_zhat at ±10% error (draw #0) on G1 unif_0.5x_sweat & 1el_5x_100k_only
        if gn == "G1":
            print("\n=== NONLINEAR VERIFICATION OF model_ci_zhat (G1, skip5_d6, err=10%, draw #0) ===", flush=True)
            for cname, z1_t, z2_t in [("unif_0.5x_sweat", z1_sw, z2_sw), ("1el_5x_100k_only", z1_vec_n, z2_dry)]:
                z1_hat = z1_t * (1.0 + 0.10 * err_draws_1[0])
                z2_hat = z2_t * (1.0 + 0.10 * err_draws_2[0])
                U1h, _, U2h, _ = _solve_exact_z("G1", z1_hat, z2_hat)
                v1f_s = cc.extract_all_protocols(fault_store[f"fault_G1_{cname}_U1"], {"skip5_d6": protos["skip5_d6"]})["skip5_d6"]
                v2f_s = cc.extract_all_protocols(fault_store[f"fault_G1_{cname}_U2"], {"skip5_d6": protos["skip5_d6"]})["skip5_d6"]
                v1h_s = cc.extract_all_protocols(U1h, {"skip5_d6": protos["skip5_d6"]})["skip5_d6"]
                v2h_s = cc.extract_all_protocols(U2h, {"skip5_d6": protos["skip5_d6"]})["skip5_d6"]
                nl_res = 100.0 * float(np.linalg.norm(cc.calibrate_ci_complex(v1f_s, v2f_s, v1h_s, v2h_s)["ddv_fd_c"])) / n2_b["skip5_d6"]
                J1_t, J2_t = J_true_map[cname]
                J1p = np.column_stack([cc.extract_all_protocols(J1_t[l], {"skip5_d6": protos["skip5_d6"]})["skip5_d6"] for l in range(16)])
                J2p = np.column_stack([cc.extract_all_protocols(J2_t[l], {"skip5_d6": protos["skip5_d6"]})["skip5_d6"] for l in range(16)])
                ln_res = 100.0 * float(np.linalg.norm(cc.calibrate_ci_complex(v1f_s, v2f_s, v1f_s + J1p @ (z1_hat - z1_t), v2f_s + J2p @ (z2_hat - z2_t))["ddv_fd_c"])) / n2_b["skip5_d6"]
                print(f"  {cname:18s} err=10% d0: nonlinear={nl_res:.5f}% vs lin_Jtrue={ln_res:.5f}% (rel_diff={abs(nl_res-ln_res)/max(nl_res,1e-12)*100:.2f}%)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(cc.RES_DIR / "expB_zl_compensation.csv", index=False)

    print("\n=== EXP B SUMMARY (skip5_d6) ===", flush=True)
    sub = df[df["protocol"] == "skip5_d6"]
    for gn in cc.GEOMS:
        print(f"\n  Geometry {gn}:")
        sg = sub[sub["geometry"] == gn]
        for cond in ("unif_0.5x_sweat", "1el_5x_100k_only", "jit_tang_0.25_d0", "jit_axial_0.5_d0"):
            sc = sg[sg["condition"] == cond]
            for _, r in sc.iterrows():
                if r["comp_mode"] in ("uncompensated", "blind_ls_4wire", "blind_ls_4w_plus_drive") or r["zl_err_pct"] in (0.0, 5.0, 10.0, 20.0):
                    if r["comp_mode"] == "linear_Jz_1step" and r["zl_err_pct"] not in (0.0, 10.0):
                        continue
                    print(
                        f"    {cond:17s} {r['comp_mode']:22s} err={r['zl_err_pct']:4.0f}% -> "
                        f"fdC={r['fdC_med_pct']:.5f}% (supp={r['suppress_vs_uncomp']:6.1f}x, ret_h30={r['les_ret_hem30_pct']:5.1f}%, fl_z={r['flat_z_floor_pct']:.5f}%)"
                    )
    print(f"\nEXP B DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
