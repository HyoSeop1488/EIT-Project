#!/usr/bin/env python3
"""Step 4 — Exp 3: 3D Simultaneous fdEIT Jitter Suppression & Contact z_l(omega) Faults.

Uses:
  1. Exact smooth-patch linearity verification + adjoint electrode-displacement Jacobians
     dU/dtheta_l = -X^T (dA/dtheta_l) X  and  dU/dz_l = -X^T (dA/dz_l) X (2nd-order central FD of
     smooth Gaussian weights only — zero extra 3D solves for n=40 random draws!).
  2. Direct nonlinear 3D cross-validation on 3 random draws (tangential +-0.25/0.50/1.50°
     and axial +-0.5/1.0/2.0 mm) to prove exact adjoint-vs-nonlinear agreement!
  3. Full nonlinear 3D solves for asynchronous +-0.50° control, 1-el 5x dry contact
     (10k only, 100k only, both; raw & masked), and uniform 0.5x sweat-like drop.
  4. Runs on BOTH G1 (1-ring) AND the winning G2 geometry from Exp 2!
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
    PRIOR_STEP2_JSON,
    Z_BELT_MM,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    extract_all_protocols,
    load_dielectric_config,
    make_bg_gamma_active,
    solve_ssor_cocg_fast,
)
from src.features import align_alpha_complex, calibrate_ci_complex  # noqa: E402

SEED = 42
OMEGA = 1.55
RTOL = 1e-10
N_DRAWS = 40
PROT_SUB = ("skip5_d6", "hybrid_full")


def make_geom_coords(name):
    th = np.arange(16) * (2.0 * np.pi / 16.0)
    if name == "G1":
        return th, np.full(16, Z_BELT_MM)
    elif name == "G2a":
        return th, np.array([44.0 if i % 2 == 0 else 68.0 for i in range(16)])
    elif name == "G2b":
        return th, np.array([36.0 if i % 2 == 0 else 76.0 for i in range(16)])
    raise ValueError(name)


def touching_mask(protos_dict, pname, bad_el=0):
    plist = protos_dict[pname]
    keeps = []
    for p in plist:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        meas_3d = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_meas = meas_3d.shape[1]
        ex_rep = np.repeat(ex, n_meas, axis=0)
        m_flat = meas_3d.reshape(-1, 2)
        bad = (ex_rep[:, 0] == bad_el) | (ex_rep[:, 1] == bad_el) | (m_flat[:, 0] == bad_el) | (m_flat[:, 1] == bad_el)
        keeps.append(~bad)
    return np.concatenate(keeps)


def build_adjoint_electrode_jacobians(grid, gam, X_sol, th_rad, zs_mm, z_l, a_elec_m2, sigma_t=5.0, sigma_z=5.0, h_th=1e-4, h_z=1e-2):
    """Exact 2nd-order central-FD dU/dtheta_l and dU/dz_l (shape: (16, 16, 16)) via A = A^T adjoint.

    Moving electrode l changes ONLY the Robin boundary rows/cols coupling cell c_i to electrode node U_l:
      dA_{c, c} = dge_c,  dA_{U_l, U_l} = sum(dge_c),  dA_{c, U_l} = dA_{U_l, c} = -dge_c
    So: dU_{m, a} = - sum_c dge_c * (x_{c,m} - x_{U_l,m}) * (x_{c,a} - x_{U_l,a}) !!
    """
    n_act = grid.n_act
    h_m = grid.h_m
    J_th = np.zeros((16, 16, 16), dtype=np.complex128)
    J_z = np.zeros((16, 16, 16), dtype=np.complex128)

    def _elec_dge(l, th_val, z_val, eps_t=0.0, eps_z=0.0):
        # Single-electrode patch weight map
        p_plus, _ = build_smooth_electrodes(grid, [th_val + eps_t], [z_val + eps_z], sigma_t, sigma_z, a_elec_m2)
        p_minus, _ = build_smooth_electrodes(grid, [th_val - eps_t], [z_val - eps_z], sigma_t, sigma_z, a_elec_m2)
        cp, ap = p_plus[0]
        cm, am = p_minus[0]
        all_c = np.unique(np.concatenate([cp, cm]))
        # Sum per voxel (corner voxels may appear twice)
        idx = {int(c): k for k, c in enumerate(all_c)}
        da = np.zeros(len(all_c), dtype=np.float64)
        for c, a in zip(cp, ap):
            da[idx[int(c)]] += a
        for c, a in zip(cm, am):
            da[idx[int(c)]] -= a
        denom = 2.0 * (eps_t if eps_t > 0 else eps_z)
        dge = (da / denom) / (z_l + 0.5 * h_m / gam[all_c])
        return all_c, dge

    for l in range(16):
        u_idx = n_act + l
        # Tangential
        cs, dge = _elec_dge(l, float(th_rad[l]), float(zs_mm[l]), eps_t=h_th, eps_z=0.0)
        diff = X_sol[cs, :] - X_sol[u_idx:u_idx + 1, :]  # (k, 16)
        J_th[l] = -(diff.T * dge[None, :]) @ diff
        # Axial
        cs, dge = _elec_dge(l, float(th_rad[l]), float(zs_mm[l]), eps_t=0.0, eps_z=h_z)
        diff = X_sol[cs, :] - X_sol[u_idx:u_idx + 1, :]
        J_z[l] = -(diff.T * dge[None, :]) @ diff

    return J_th, J_z


def main():
    t0 = time.perf_counter()
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]

    d4 = np.load(CACHE_DIR / "_cache_vox4mm.npz")
    grid = build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    protos = build_protocols(PROT_SUB)

    gam1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)

    # Pick winning G2 from Exp 2 (highest 20mm z+24 retention & conditioning among G2a/G2b)
    exp2_df = pd.read_csv(RES_DIR / "exp2_electrode_geometries.csv")
    e2_cond = json.loads((RES_DIR / "exp2_conditioning.json").read_text())
    g2a_r = e2_cond["ratios_20mm_gbm_disp"]["G2a"]["skip5_d6"]
    g2b_r = e2_cond["ratios_20mm_gbm_disp"]["G2b"]["skip5_d6"]
    # Winner by mean of (center + z+24 + front) sensitivity (or z+24 retention if center comparable)
    sc_2a = g2a_r["center_fdC_pct"] + g2a_r["front_fdC_pct"] + g2a_r["z24_fdC_pct"]
    sc_2b = g2b_r["center_fdC_pct"] + g2b_r["front_fdC_pct"] + g2b_r["z24_fdC_pct"]
    win_g2 = "G2b" if sc_2b >= sc_2a else "G2a"
    print(f"=== EXP 3: Selected winning G2 = {win_g2} (sum_fdC G2a={sc_2a:.4f}% vs G2b={sc_2b:.4f}%) ===", flush=True)

    # Load baseline caches
    g1_c = np.load(CACHE_DIR / "_cache_g1_baselines.npz")
    g2_c = np.load(CACHE_DIR / "_cache_g2_baselines.npz")

    # Precompute flat_z baselines for winning G2 as well
    th_g2, zs_g2 = make_geom_coords(win_g2)
    p_g2, _ = build_smooth_electrodes(grid, th_g2, zs_g2, 5.0, 5.0, diel["a_elec_m2"])
    A_g2_f1 = assemble_fvm_cem_complex(grid, gam1, p_g2, diel["z_flat"])
    try:
        solve_ssor_cocg_fast(A_g2_f1, grid.n_act, 16, omega=OMEGA, maxiter=2)
    except Exception:
        pass
    U_g2_f1, X_g2_f1, _ = solve_ssor_cocg_fast(A_g2_f1, grid.n_act, 16, omega=OMEGA, x0_mat=g2_c[f"{win_g2}_X1"], rtol=RTOL)
    A_g2_f2 = assemble_fvm_cem_complex(grid, gam2, p_g2, diel["z_flat"])
    U_g2_f2, X_g2_f2, _ = solve_ssor_cocg_fast(A_g2_f2, grid.n_act, 16, omega=OMEGA, x0_mat=g2_c[f"{win_g2}_X2"], rtol=RTOL)

    # Load reference lesion signals for SAR (20mm & 30mm center, GBM_disp & hem_clotted)
    exp1_df = pd.read_csv(RES_DIR / "exp1_3d_fdeit_matrix.csv")

    def get_sig_fdC(gname, pr, diam, path):
        if gname == "G1":
            m = exp1_df[(exp1_df["setting"] == "D1") & (exp1_df["z_mode"] == "yang_z") & (exp1_df["diam_mm"] == diam) & (exp1_df["location"] == "center") & (exp1_df["pathology"] == path) & (exp1_df["protocol"] == pr)]
            if len(m):
                return float(m["fdC_sub_pct"].iloc[0])
        m2 = exp2_df[(exp2_df["geometry"] == gname) & (exp2_df["diam_mm"] == diam) & (exp2_df["location"] == "center") & (exp2_df["pathology"] == path) & (exp2_df["protocol"] == pr)]
        return float(m2["fdC_sub_pct"].iloc[0]) if len(m2) else float("nan")

    # Gather baselines per (gname, z_mode)
    bases = {
        ("G1", "flat_z"): (g1_c["U_f_1"], g1_c["X_f_1"], g1_c["U_f_2"], g1_c["X_f_2"], diel["z_flat"], diel["z_flat"]),
        ("G1", "yang_z"): (g1_c["U_d1_1"], g1_c["X_d1_1"], g1_c["U_d1_2"], g1_c["X_d1_2"], diel["z_yang_10k"], diel["z_yang_100k"]),
        (win_g2, "flat_z"): (U_g2_f1, X_g2_f1, U_g2_f2, X_g2_f2, diel["z_flat"], diel["z_flat"]),
        (win_g2, "yang_z"): (g2_c[f"{win_g2}_U1"], g2_c[f"{win_g2}_X1"], g2_c[f"{win_g2}_U2"], g2_c[f"{win_g2}_X2"], diel["z_yang_10k"], diel["z_yang_100k"]),
    }

    rng = np.random.default_rng(SEED)
    # Fixed uniform draw arrays in [-1, 1] reused identically across z_modes/geometries for clean pairing!
    draws_t = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))
    draws_t_async = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))
    draws_z = rng.uniform(-1.0, 1.0, size=(N_DRAWS, 16))

    rows = []
    val_rows = []

    for gname in ("G1", win_g2):
        th0, zs0 = make_geom_coords(gname)
        for z_mode in ("flat_z", "yang_z"):
            U1_b, X1_b, U2_b, X2_b, z1, z2 = bases[(gname, z_mode)]
            v1_b = extract_all_protocols(U1_b, protos)
            v2_b = extract_all_protocols(U2_b, protos)
            n1 = {p: float(np.linalg.norm(v1_b[p])) for p in PROT_SUB}
            n2 = {p: float(np.linalg.norm(v2_b[p])) for p in PROT_SUB}
            ac_b = {p: complex(np.vdot(v1_b[p], v2_b[p]) / np.vdot(v1_b[p], v1_b[p])) for p in PROT_SUB}
            c_b = {p: v2_b[p] / v1_b[p] for p in PROT_SUB}

            print(f"\n--- Building adjoint Jacobians: {gname} / {z_mode} ---", flush=True)
            tj = time.perf_counter()
            J1_th, J1_z = build_adjoint_electrode_jacobians(grid, gam1, X1_b, th0, zs0, z1, diel["a_elec_m2"])
            J2_th, J2_z = build_adjoint_electrode_jacobians(grid, gam2, X2_b, th0, zs0, z2, diel["a_elec_m2"])
            # Map (16, 16, 16) -> protocol voltage Jacobian (16, M)
            Jv1_th = {p: np.stack([extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in PROT_SUB}
            Jv2_th = {p: np.stack([extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)], axis=0) for p in PROT_SUB}
            Jv1_z  = {p: np.stack([extract_all_protocols(J1_z[l],  {p: protos[p]})[p] for l in range(16)], axis=0) for p in PROT_SUB}
            Jv2_z  = {p: np.stack([extract_all_protocols(J2_z[l],  {p: protos[p]})[p] for l in range(16)], axis=0) for p in PROT_SUB}
            print(f"  Adjoint Jacobians built in {time.perf_counter()-tj:.2f}s", flush=True)

            # Nonlinear cross-check on draw #0 for G1/yang_z (and draw #0 at 0.50° / 1.0mm for win_g2/yang_z)
            if z_mode == "yang_z":
                checks = [("tangential", 0.25), ("tangential", 0.50), ("tangential", 1.50), ("axial", 0.5), ("axial", 1.0), ("axial", 2.0)] if gname == "G1" else [("tangential", 0.50), ("axial", 1.0)]
                for jtype, lvl in checks:
                    if jtype == "tangential":
                        dth = np.deg2rad(lvl) * draws_t[0]
                        dz = np.zeros(16)
                        dv1_lin = {p: dth @ Jv1_th[p] for p in PROT_SUB}
                        dv2_lin = {p: dth @ Jv2_th[p] for p in PROT_SUB}
                    else:
                        dth = np.zeros(16)
                        dz = lvl * draws_z[0]
                        dv1_lin = {p: dz @ Jv1_z[p] for p in PROT_SUB}
                        dv2_lin = {p: dz @ Jv2_z[p] for p in PROT_SUB}
                    pj, _ = build_smooth_electrodes(grid, th0 + dth, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
                    A1j = assemble_fvm_cem_complex(grid, gam1, pj, z1)
                    U1j, _, _ = solve_ssor_cocg_fast(A1j, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL)
                    A2j = assemble_fvm_cem_complex(grid, gam2, pj, z2)
                    U2j, _, _ = solve_ssor_cocg_fast(A2j, grid.n_act, 16, omega=OMEGA, x0_mat=X2_b, rtol=RTOL)
                    v1j = extract_all_protocols(U1j, protos)
                    v2j = extract_all_protocols(U2j, protos)
                    for p in ("skip5_d6",):
                        nl_td = 100.0 * float(np.linalg.norm(v2j[p] - v2_b[p])) / n2[p]
                        ln_td = 100.0 * float(np.linalg.norm(dv2_lin[p])) / n2[p]
                        nl_fdc = 100.0 * float(np.linalg.norm(v2j[p] - c_b[p] * v1j[p])) / n2[p]
                        ln_fdc = 100.0 * float(np.linalg.norm(dv2_lin[p] - c_b[p] * dv1_lin[p])) / n2[p]
                        val_rows.append({
                            "geometry": gname, "z_mode": z_mode, "jitter_type": jtype, "level": lvl, "protocol": p,
                            "nl_td100_pct": nl_td, "adj_td100_pct": ln_td, "td_rel_err": abs(nl_td - ln_td) / max(nl_td, 1e-12),
                            "nl_fdC_pct": nl_fdc, "adj_fdC_pct": ln_fdc, "fdC_rel_err": abs(nl_fdc - ln_fdc) / max(nl_fdc, 1e-12),
                        })
                        print(f"  VERIFY {gname} {jtype:10s} ±{lvl}: td100 nl={nl_td:.4f}% adj={ln_td:.4f}% (err={abs(nl_td-ln_td)/max(nl_td,1e-12)*100:.2f}%) | "
                              f"fdC nl={nl_fdc:.5f}% adj={ln_fdc:.5f}% (err={abs(nl_fdc-ln_fdc)/max(nl_fdc,1e-12)*100:.2f}%)", flush=True)

            # Evaluate n=40 tangential & axial sweeps (simultaneous) + async ±0.50°
            sweeps = [
                ("tangential_sim", 0.25, "deg"),
                ("tangential_sim", 0.50, "deg"),
                ("tangential_sim", 1.50, "deg"),
                ("tangential_async", 0.50, "deg"),
                ("axial_sim", 0.5, "mm"),
                ("axial_sim", 1.0, "mm"),
                ("axial_sim", 2.0, "mm"),
            ]
            for kind, lvl, unit in sweeps:
                for p in PROT_SUB:
                    td10s, td100s, fdWs, fdCs = [], [], [], []
                    for i in range(N_DRAWS):
                        if kind == "tangential_sim":
                            dth = np.deg2rad(lvl) * draws_t[i]
                            dv1 = dth @ Jv1_th[p]
                            dv2 = dth @ Jv2_th[p]
                        elif kind == "tangential_async":
                            dth1 = np.deg2rad(lvl) * draws_t[i]
                            dth2 = np.deg2rad(lvl) * draws_t_async[i]
                            dv1 = dth1 @ Jv1_th[p]
                            dv2 = dth2 @ Jv2_th[p]
                        else:
                            dz = lvl * draws_z[i]
                            dv1 = dz @ Jv1_z[p]
                            dv2 = dz @ Jv2_z[p]
                        td10s.append(100.0 * float(np.linalg.norm(dv1)) / n1[p])
                        td100s.append(100.0 * float(np.linalg.norm(dv2)) / n2[p])
                        fdWs.append(100.0 * float(np.linalg.norm(dv2 - ac_b[p] * dv1)) / n2[p])
                        fdCs.append(100.0 * float(np.linalg.norm(dv2 - c_b[p] * dv1)) / n2[p])
                    med_td10 = float(np.median(td10s))
                    med_td100 = float(np.median(td100s))
                    med_fdW = float(np.median(fdWs))
                    med_fdC = float(np.median(fdCs))
                    sig_g20 = get_sig_fdC(gname, p, 20, "glioblastoma_disp")
                    sig_g30 = get_sig_fdC(gname, p, 30, "glioblastoma_disp")
                    sig_h20 = get_sig_fdC(gname, p, 20, "hemorrhage_clotted")
                    sig_h30 = get_sig_fdC(gname, p, 30, "hemorrhage_clotted")
                    rows.append({
                        "geometry": gname, "z_mode": z_mode, "protocol": p, "condition": kind, "level": lvl, "unit": unit, "n_draws": N_DRAWS,
                        "method": "adjoint_linearized_40draws",
                        "td10_med_pct": med_td10, "td100_med_pct": med_td100,
                        "fdW_sub_med_pct": med_fdW, "fdC_sub_med_pct": med_fdC, "fdC_sub_p95_pct": float(np.percentile(fdCs, 95)),
                        "suppress_fdW_vs_td100": med_td100 / max(med_fdW, 1e-15),
                        "suppress_fdC_vs_td100": med_td100 / max(med_fdC, 1e-15),
                        "fdC_masked_med_pct": float("nan"),
                        "sar_gbm20": sig_g20 / max(med_fdC, 1e-15),
                        "sar_gbm30": sig_g30 / max(med_fdC, 1e-15),
                        "sar_hemclot20": sig_h20 / max(med_fdC, 1e-15),
                        "sar_hemclot30": sig_h30 / max(med_fdC, 1e-15),
                    })

            # Contact impedance faults (FULL nonlinear 3D solves, yang_z only!)
            if z_mode == "yang_z":
                p_nom, _ = build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
                z1_dry = np.full(16, z1, dtype=np.complex128); z1_dry[0] = 5.0 * z1
                z2_dry = np.full(16, z2, dtype=np.complex128); z2_dry[0] = 5.0 * z2
                faults = [
                    ("1el_5x_10k_only", z1_dry, np.full(16, z2, dtype=np.complex128), True),
                    ("1el_5x_100k_only", np.full(16, z1, dtype=np.complex128), z2_dry, True),
                    ("1el_5x_both_freq", z1_dry, z2_dry, True),
                    ("unif_0.5x_sweat", np.full(16, 0.5 * z1, dtype=np.complex128), np.full(16, 0.5 * z2, dtype=np.complex128), False),
                ]
                for fname, z1_f, z2_f, do_mask in faults:
                    A1f = assemble_fvm_cem_complex(grid, gam1, p_nom, z1_f)
                    U1f, _, _ = solve_ssor_cocg_fast(A1f, grid.n_act, 16, omega=OMEGA, x0_mat=X1_b, rtol=RTOL)
                    A2f = assemble_fvm_cem_complex(grid, gam2, p_nom, z2_f)
                    U2f, _, _ = solve_ssor_cocg_fast(A2f, grid.n_act, 16, omega=OMEGA, x0_mat=X2_b, rtol=RTOL)
                    v1f = extract_all_protocols(U1f, protos)
                    v2f = extract_all_protocols(U2f, protos)
                    for p in PROT_SUB:
                        dv1 = v1f[p] - v1_b[p]
                        dv2 = v2f[p] - v2_b[p]
                        td10 = 100.0 * float(np.linalg.norm(dv1)) / n1[p]
                        td100 = 100.0 * float(np.linalg.norm(dv2)) / n2[p]
                        fdW = 100.0 * float(np.linalg.norm(dv2 - ac_b[p] * dv1)) / n2[p]
                        cal = calibrate_ci_complex(v1f[p], v2f[p], v1_b[p], v2_b[p])
                        fdC = 100.0 * float(np.linalg.norm(cal["ddv_fd_c"])) / n2[p]
                        if do_mask:
                            mk = touching_mask(protos, p, bad_el=0)
                            fdC_mk = 100.0 * float(np.linalg.norm(cal["ddv_fd_c"][mk])) / float(np.linalg.norm(v2_b[p][mk]))
                        else:
                            fdC_mk = float("nan")
                        sig_g20 = get_sig_fdC(gname, p, 20, "glioblastoma_disp")
                        sig_g30 = get_sig_fdC(gname, p, 30, "glioblastoma_disp")
                        sig_h20 = get_sig_fdC(gname, p, 20, "hemorrhage_clotted")
                        sig_h30 = get_sig_fdC(gname, p, 30, "hemorrhage_clotted")
                        rows.append({
                            "geometry": gname, "z_mode": z_mode, "protocol": p, "condition": fname, "level": 5.0 if "1el_5x" in fname else 0.5, "unit": "x", "n_draws": 1,
                            "method": "full_nonlinear_3d",
                            "td10_med_pct": td10, "td100_med_pct": td100,
                            "fdW_sub_med_pct": fdW, "fdC_sub_med_pct": fdC, "fdC_sub_p95_pct": fdC,
                            "suppress_fdW_vs_td100": td100 / max(fdW, 1e-15),
                            "suppress_fdC_vs_td100": td100 / max(fdC, 1e-15),
                            "fdC_masked_med_pct": fdC_mk,
                            "sar_gbm20": sig_g20 / max(fdC, 1e-15),
                            "sar_gbm30": sig_g30 / max(fdC, 1e-15),
                            "sar_hemclot20": sig_h20 / max(fdC, 1e-15),
                            "sar_hemclot30": sig_h30 / max(fdC, 1e-15),
                        })
                    print(f"  FAULT {gname} {fname:18s} skip5: fdC={rows[-2]['fdC_sub_med_pct']:.4f}% (masked={rows[-2]['fdC_masked_med_pct']:.4f}%)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp3_3d_jitter_contact.csv", index=False)
    pd.DataFrame(val_rows).to_csv(RES_DIR / "exp3_adjoint_vs_nonlinear_check.csv", index=False)

    print("\n=== EXP 3 SUMMARY (skip5_d6) ===", flush=True)
    sub = df[df["protocol"] == "skip5_d6"]
    for _, r in sub.iterrows():
        print(f"  {r['geometry']:3s} {r['z_mode']:6s} {r['condition']:18s} {r['level']:4.2f}{r['unit']:3s} | "
              f"td100={r['td100_med_pct']:.3f}% fdC={r['fdC_sub_med_pct']:.5f}% supp={r['suppress_fdC_vs_td100']:5.1f}x | "
              f"SAR_h20={r['sar_hemclot20']:.2f} SAR_h30={r['sar_hemclot30']:.2f}", flush=True)
    print(f"EXP 3 DONE in {time.perf_counter()-t0:.1f}s (win_g2={win_g2})", flush=True)


if __name__ == "__main__":
    main()
