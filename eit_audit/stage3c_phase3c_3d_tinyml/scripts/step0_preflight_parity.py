#!/usr/bin/env python3
"""Step 0 — Preflight, 3888381 parity gate for promoted src/fvm3d_cem.py & src/robust_pperp.py,
numba vs SciPy fallback parity, cyclic-shift equivariance check, and timing probe.

Strictly read-only on src/, configs/, notebooks/, and prior frozen eit_audit/stage*/ dirs.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DIR = Path("/content/EIT-Project")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src import fvm3d_cem as fvm
from src import protocols as pr
from src import robust_pperp as rp
from src.features import calibrate_ci_complex

# Read-only reference loaders from prior audit scripts (for exact dielectric config parity)
PRIOR_FDEIT3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "scripts"
PRIOR_PATHSENS_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_pathsens3d" / "scripts"
for _p in (str(PRIOR_FDEIT3D_SCRIPTS), str(PRIOR_PATHSENS_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fvm3d_complex import PRIOR_STEP2_JSON, load_dielectric_config, make_bg_gamma_active
from cases_loader import load_all_15_cases

DL_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
MSH_PATH = DL_DIR / "realistic_tet_mesh_6c.msh"
EXPECTED_MD5 = "247d5f512295fb4fd8fe66031ba059fc"
OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_phase3c_3d_tinyml"
LOG_DIR = OUT_DIR / "logs"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"

PROTS = ("opp_unique_d8", "skip5_d6")
GEOM = "G2a"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_gammas(grid, diel, bg_dict):
    g1 = make_bg_gamma_active(grid.act_labels, bg_dict, 0, diel["f1_hz"], diel["eps0"])
    g2 = make_bg_gamma_active(grid.act_labels, bg_dict, 1, diel["f2_hz"], diel["eps0"])
    return g1, g2


def scale_bg_pair(pair, s):
    return ((pair[0][0] * s, pair[0][1] * s), (pair[1][0] * s, pair[1][1] * s))


def build_nuisance_from_src(grid, diel, protos, th0, zs0, base, prot):
    J1_th, J1_ax, J1_zl = fvm.build_adjoint_jacobians_all(
        grid, base["gam1"], base["X1"], th0, zs0, base["z1"], diel["a_elec_m2"]
    )
    J2_th, J2_ax, J2_zl = fvm.build_adjoint_jacobians_all(
        grid, base["gam2"], base["X2"], th0, zs0, base["z2"], diel["a_elec_m2"]
    )
    v1_b = fvm.extract_all_protocols(base["U1"], {prot: protos[prot]})[prot]
    v2_b = fvm.extract_all_protocols(base["U2"], {prot: protos[prot]})[prot]

    def _cols(Jlist):
        return np.column_stack(
            [fvm.extract_all_protocols(Jlist[l], {prot: protos[prot]})[prot] for l in range(16)]
        )

    return rp.build_nuisance_matrix_real(
        _cols(J1_th), _cols(J1_ax), _cols(J1_zl),
        _cols(J2_th), _cols(J2_ax), _cols(J2_zl),
        v1_b, v2_b, base["z1"], base["z2"],
    )


def check_synthetic_numba_vs_scipy() -> dict:
    """Compare src.fvm3d_cem numba vs pure-NumPy/SciPy fallback on a synthetic 8x8x8 3D FVM-CEM problem."""
    nx = ny = nz = 8
    vol = np.ones((nx, ny, nz), dtype=np.int32)
    xs = np.arange(nx, dtype=np.float64) * 10.0
    ys = np.arange(ny, dtype=np.float64) * 10.0
    zs = np.arange(nz, dtype=np.float64) * 10.0
    cxy = [35.0, 35.0]
    grid = fvm.build_fvm_grid(vol, xs, ys, zs, iz_belt=4, center_xy=cxy)
    th = np.arange(8, dtype=np.float64) * (2.0 * np.pi / 8.0)
    zz = np.full(8, 40.0, dtype=np.float64)
    patches, _ = fvm.build_smooth_electrodes(grid, th, zz, sigma_t_mm=10.0, sigma_z_mm=10.0, a_elec_m2=1e-4)
    gam = fvm.admittivity(0.25, 4000.0, 100000.0) * np.ones(grid.n_act, dtype=np.complex128)
    # Add a small interior heterogeneity
    mask_inc = fvm.make_sphere_mask_brain(grid, [40.0, 35.0, 40.0], 20.0, brain_labels=(1,))
    gam[mask_inc] = fvm.admittivity(0.55, 7000.0, 100000.0)
    z_l = 0.0096 - 0.0026j
    A = fvm.assemble_fvm_cem_complex(grid, gam, patches, z_l, check_sym=True)
    sym_err = fvm.check_symmetry(A)

    U_nb, X_nb, st_nb = fvm.solve_all_electrodes_fvm3d(
        A, grid.n_act, L=8, omega=1.4, rtol=1e-12, maxiter=2000, batch_size=4, use_numba=True
    )
    U_sp, X_sp, st_sp = fvm.solve_all_electrodes_fvm3d(
        A, grid.n_act, L=8, omega=1.4, rtol=1e-12, maxiter=2000, batch_size=4, use_numba=False
    )
    rel_X = float(np.linalg.norm(X_nb - X_sp) / max(float(np.linalg.norm(X_sp)), 1e-30))
    rel_U = float(np.linalg.norm(U_nb - U_sp) / max(float(np.linalg.norm(U_sp)), 1e-30))
    return {
        "n_act": int(grid.n_act),
        "sym_err": sym_err,
        "numba_iters": st_nb["tot_iters"],
        "scipy_iters": st_sp["tot_iters"],
        "numba_max_rel_res": st_nb["max_rel_res"],
        "scipy_max_rel_res": st_sp["max_rel_res"],
        "numba_time_s": st_nb["solve_time_s"],
        "scipy_time_s": st_sp["solve_time_s"],
        "rel_diff_X": rel_X,
        "rel_diff_U": rel_U,
        "pass": bool(rel_X <= 1e-10 and rel_U <= 1e-10),
    }


def check_cyclic_equivariance() -> dict:
    """Verify exact rel-order cyclic-shift permutation equivariance for skip5_d6 & opp_unique_d8."""
    res = {}
    for pname in PROTS:
        pairs_rel = pr.build_protocol_pairs(pname, n_el=16, rel_order=True)
        plist = pr.build_excitation_protocol(pname, n_el=16)
        ord2d = pr.build_rel_order_index(plist[0].ex_mat, plist[0].meas_mat, n_el=16)
        rng = np.random.default_rng(42)
        v_std = rng.normal(size=len(pairs_rel))
        v_rel = pr.to_rel_order(v_std, ord2d)  # (n_exc, n_meas)
        errs = {}
        if pname == "skip5_d6":
            for shift in (1, 2, 3, 7, 8, 15):
                pi, sv = pr.build_channel_perm_from_pairs(pairs_rel, lambda e, s=shift: (e + s) % 16)
                v_perm = (v_rel.reshape(-1)[pi] * sv).reshape(v_rel.shape)
                v_ref = np.roll(v_rel, shift=-shift, axis=0)
                errs[f"shift_{shift}"] = float(np.max(np.abs(v_perm - v_ref)))
        else:
            # Expand opp_unique_d8 (8, 12) -> exact 16-drive antiparallel ring (16, 12):
            # When (a, b) -> (b, a) = (a+8, b+8), relative meas indices shift by +8 -> swap halves [0:6] <-> [6:12] and negate!
            v_opp16 = np.vstack([v_rel, -np.roll(v_rel, shift=6, axis=1)])  # (16, 12)
            # Also verify against full 16-drive protocol pairs
            import pyeit.eit.protocol as pmod
            p_full = pmod.create(n_el=16, dist_exc=8, step_meas=1, parser_meas="std")
            ord_f = pr.build_rel_order_index(p_full.ex_mat, p_full.meas_mat, n_el=16)
            m3_f = p_full.meas_mat.reshape(16, 12, 2)
            rows_f = np.empty((16 * 12, 4), dtype=np.int64)
            rows_f[:, :2] = np.repeat(p_full.ex_mat, 12, axis=0)[ord_f.reshape(-1)]
            rows_f[:, 2:] = m3_f.reshape(-1, 2)[ord_f.reshape(-1)]
            for shift in (1, 2, 3, 7, 8, 15):
                pi_f, sv_f = pr.build_channel_perm_from_pairs(rows_f, lambda e, s=shift: (e + s) % 16)
                v_perm = (v_opp16.reshape(-1)[pi_f] * sv_f).reshape(16, 12)
                v_ref = np.roll(v_opp16, shift=-shift, axis=0)
                errs[f"shift_{shift}"] = float(np.max(np.abs(v_perm - v_ref)))
        max_err = max(errs.values())
        res[pname] = {
            "rel_order_shape": list(ord2d.shape),
            "ring_expansion_for_conv": [16, int(ord2d.shape[1])],
            "shift_max_abs_err": errs,
            "max_err": max_err,
            "pass": bool(max_err < 1e-10),
        }
    return res


def main():
    t0 = time.perf_counter()
    for d in (OUT_DIR, LOG_DIR, RES_DIR, PLOT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    lines = []

    def log(msg: str):
        print(msg, flush=True)
        lines.append(msg)

    log("=== STEP 0: PREFLIGHT, 3888381 PARITY GATE & TIMING PROBE ===")
    log(f"Python: {sys.version.splitlines()[0]} | Platform: {platform.platform()}")
    pkg_vers = {}
    for pkg in ("numpy", "scipy", "pandas", "matplotlib", "sklearn", "numba", "torch"):
        try:
            m = __import__(pkg)
            pkg_vers[pkg] = getattr(m, "__version__", "installed")
        except Exception:
            pkg_vers[pkg] = "MISSING"
    import torch
    pkg_vers["cuda_available"] = bool(torch.cuda.is_available())
    pkg_vers["HAS_NUMBA_fvm3d"] = bool(fvm.HAS_NUMBA)
    log(f"Packages: {json.dumps(pkg_vers)}")

    # Verify exact public signatures used downstream
    sigs = {
        "fvm.assemble_fvm_cem_complex": str(inspect.signature(fvm.assemble_fvm_cem_complex)),
        "fvm.solve_all_electrodes_fvm3d": str(inspect.signature(fvm.solve_all_electrodes_fvm3d)),
        "fvm.solve_ssor_cocg_batch": str(inspect.signature(fvm.solve_ssor_cocg_batch)),
        "fvm.BrainAdjointModel": str(inspect.signature(fvm.BrainAdjointModel.__init__)),
        "fvm.BrainAdjointModel.predict_mw_born": str(inspect.signature(fvm.BrainAdjointModel.predict_mw_born)),
        "rp.build_robust_pperp": str(inspect.signature(rp.build_robust_pperp)),
        "rp.DEFAULT_PRESET": rp.DEFAULT_PRESET,
        "rp.rank1_detrend": str(inspect.signature(rp.rank1_detrend)),
        "rp.huber_irls_fit": str(inspect.signature(rp.huber_irls_fit)),
        "rp.compensate_zl_gated": str(inspect.signature(rp.compensate_zl_gated)),
    }
    log("Verified src/ signatures:")
    for k, v in sigs.items():
        log(f"  {k}: {v}")

    # 1. MD5 check on 3888381 mesh
    assert MSH_PATH.exists(), f"Missing {MSH_PATH}"
    got_md5 = md5_file(MSH_PATH)
    assert got_md5 == EXPECTED_MD5, f"MD5 mismatch: {got_md5} != {EXPECTED_MD5}"
    log(f"MD5 OK: {MSH_PATH.name} == {got_md5}")

    # 2. Cyclic-shift equivariance check
    cyc = check_cyclic_equivariance()
    for p, info in cyc.items():
        log(f"Cyclic equivariance [{p}]: max_err={info['max_err']:.2e}, ring_shape={info['ring_expansion_for_conv']}, pass={info['pass']}")
    assert all(v["pass"] for v in cyc.values()), "Cyclic equivariance check FAILED!"

    # 3. Synthetic numba vs scipy fallback parity
    nb_syn = check_synthetic_numba_vs_scipy() if fvm.HAS_NUMBA else {"skipped": True, "reason": "numba absent"}
    log(f"Numba vs SciPy synthetic: {json.dumps(nb_syn)}")
    if fvm.HAS_NUMBA:
        assert nb_syn["pass"], f"Numba vs SciPy synthetic parity FAILED: {nb_syn}"

    # 4. Load 4.0 mm grid & dielectric config
    d4 = np.load(DL_DIR / "_cache_vox4mm.npz")
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    diel = load_dielectric_config()
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    grid = fvm.build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    th0, zs0, g_label = fvm.make_g2a_coords()
    protos = fvm.build_protocols(PROTS)
    patches_d1, _ = fvm.build_smooth_electrodes(grid, th0, zs0, a_elec_m2=diel["a_elec_m2"])
    log(f"Grid: shape={grid.vol.shape}, n_act={grid.n_act:,}, {g_label}")

    # 5. Load cached baselines & perturbation draws (read-only)
    base_store = dict(np.load(DL_DIR / "_cache_stage3c_baselines.npz"))
    rob_store = dict(np.load(DL_DIR / "_cache_stage3d_robust.npz"))
    ctr_store = dict(np.load(DL_DIR / "_cache_stage3c_center.npz"))
    pert_p = dict(np.load(DL_DIR / "_cache_stage3c_expA_perts.npz"))
    pert_e = dict(np.load(DL_DIR / "_cache_loc_stress_expA_extra.npz"))

    def _load_base(cond, bg_dict):
        g1, g2 = make_gammas(grid, diel, bg_dict)
        st = rob_store if f"{GEOM}_{cond}_U1" in rob_store else base_store
        return {
            "U1": st[f"{GEOM}_{cond}_U1"], "X1": st[f"{GEOM}_{cond}_X1"],
            "U2": st[f"{GEOM}_{cond}_U2"], "X2": st[f"{GEOM}_{cond}_X2"],
            "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
        }

    bg_d1 = diel["bg_d1"]
    bg_sk05 = {k: (scale_bg_pair(v, 0.5) if k in (2, 3) else v) for k, v in bg_d1.items()}
    bg_sk06 = {k: (scale_bg_pair(v, 0.6) if k in (2, 3) else v) for k, v in bg_d1.items()}
    bg_sk17 = {k: (scale_bg_pair(v, 1.7) if k in (2, 3) else v) for k, v in bg_d1.items()}

    b_d1 = _load_base("D1_matched", bg_d1)
    b_sk05 = _load_base("skull_0.5x", bg_sk05)
    b_sk06 = _load_base("skull_0.6x", bg_sk06)
    b_sk17 = _load_base("skull_1.7x", bg_sk17)

    # 6. Fresh 3888381 parity solve via src.fvm3d_cem (cold f2 D1 residual check: numba vs scipy_fallback!)
    t_nb0 = time.perf_counter()
    A2_d1 = fvm.assemble_fvm_cem_complex(grid, b_d1["gam2"], patches_d1, b_d1["z2"], check_sym=True)
    sym_A2_3888 = fvm.check_symmetry(A2_d1)
    # 1-RHS cold residual check comparing numba vs scipy_fallback (fast!)
    b_test = np.zeros(grid.n_act + 16, dtype=np.complex128)
    b_test[grid.n_act : grid.n_act + 16] = -1.0 / 16.0
    b_test[grid.n_act] += 1.0
    x_nb1, st_nb1 = fvm.solve_ssor_cocg_batch(A2_d1, b_test, omega=1.55, rtol=1e-10, use_numba=True)
    # Compare single-RHS residual against SciPy fallback using same matrix (note SciPy SSOR on 60k may take ~20-40 s)
    t_sc0 = time.perf_counter()
    x_sp1, st_sp1 = fvm.solve_ssor_cocg_batch(A2_d1, b_test, omega=1.55, rtol=1e-10, use_numba=False)
    rel_3888_nb_sp = float(np.linalg.norm(x_nb1 - x_sp1) / max(float(np.linalg.norm(x_sp1)), 1e-30))
    res_nb1 = float(np.linalg.norm(A2_d1 @ x_nb1 - b_test) / np.linalg.norm(b_test))
    res_sp1 = float(np.linalg.norm(A2_d1 @ x_sp1 - b_test) / np.linalg.norm(b_test))
    nb_3888 = {
        "sym_A2": sym_A2_3888,
        "numba_res": res_nb1,
        "scipy_res": res_sp1,
        "numba_iters": st_nb1["tot_iters"],
        "scipy_iters": st_sp1["tot_iters"],
        "numba_time_s": st_nb1["solve_time_s"],
        "scipy_time_s": st_sp1["solve_time_s"],
        "rel_diff_x": rel_3888_nb_sp,
        "pass": bool(rel_3888_nb_sp <= 1e-9 and res_nb1 <= 1.05e-10 and res_sp1 <= 1.05e-10),
    }
    log(f"3888381 Numba vs SciPy 1-RHS check: {json.dumps(nb_3888)}")
    assert nb_3888["pass"], f"3888381 Numba vs SciPy check FAILED: {nb_3888}"

    # 7. Fresh 2x8 batched warm-started timing probe via src.fvm3d_cem on 30 mm ctr hem_clot_yang16_cd_wmscaled
    all_cases, _ = load_all_15_cases()
    cmap = {c.case_id: c for c in all_cases}
    c_hem = cmap["hem_clot_yang16_cd_wmscaled"]
    c_gbm = cmap["gbm_rasool_solid_flat_er15"]
    c30_mm = [22.65, -0.52, 56.0]
    m30 = fvm.make_sphere_mask_brain(grid, c30_mm, 30.0)
    g1_h = b_d1["gam1"].copy()
    g2_h = b_d1["gam2"].copy()
    g1_h[m30] = fvm.admittivity(c_hem.sigma_f1, c_hem.eps_r_f1, diel["f1_hz"], diel["eps0"])
    g2_h[m30] = fvm.admittivity(c_hem.sigma_f2, c_hem.eps_r_f2, diel["f2_hz"], diel["eps0"])

    t_p0 = time.perf_counter()
    A1_h = fvm.assemble_fvm_cem_complex(grid, g1_h, patches_d1, b_d1["z1"], check_sym=True)
    U1_h, _, st1_h = fvm.solve_all_electrodes_fvm3d(
        A1_h, grid.n_act, L=16, omega=1.55, x0_mat=b_d1["X1"], rtol=1e-10, batch_size=8, use_numba=True
    )
    A2_h = fvm.assemble_fvm_cem_complex(grid, g2_h, patches_d1, b_d1["z2"], check_sym=True)
    U2_h, _, st2_h = fvm.solve_all_electrodes_fvm3d(
        A2_h, grid.n_act, L=16, omega=1.55, x0_mat=b_d1["X2"], rtol=1e-10, batch_size=8, use_numba=True
    )
    t_pair_warm = time.perf_counter() - t_p0
    log(
        f"Warm-started 2x8 pair probe (f1+f2): {t_pair_warm:.2f} s "
        f"(f1: {st1_h['solve_time_s']}s res={st1_h['max_rel_res']:.2e} recip={st1_h['recip_err']:.2e}; "
        f"f2: {st2_h['solve_time_s']}s res={st2_h['max_rel_res']:.2e} recip={st2_h['recip_err']:.2e})"
    )

    # Also time a cold D1 baseline f1+f2 check
    v1_r = fvm.extract_all_protocols(b_d1["U1"], protos)
    v2_r = fvm.extract_all_protocols(b_d1["U2"], protos)
    v1_h_fresh = fvm.extract_all_protocols(U1_h, protos)
    v2_h_fresh = fvm.extract_all_protocols(U2_h, protos)
    m_fresh_opp8 = fvm.compute_fd_metrics(v1_r["opp_unique_d8"], v2_r["opp_unique_d8"], v1_h_fresh["opp_unique_d8"], v2_h_fresh["opp_unique_d8"])
    fdC_fresh = m_fresh_opp8["fdC_sub_pct"]

    # Check cached center parity too
    v1_hc = fvm.extract_all_protocols(ctr_store["G2a_D1_30ctr_hem_clot_yang16_cd_wmscaled_U1"], protos)
    v2_hc = fvm.extract_all_protocols(ctr_store["G2a_D1_30ctr_hem_clot_yang16_cd_wmscaled_U2"], protos)
    m_cache_opp8 = fvm.compute_fd_metrics(v1_r["opp_unique_d8"], v2_r["opp_unique_d8"], v1_hc["opp_unique_d8"], v2_hc["opp_unique_d8"])

    # 8. Build promoted src.robust_pperp projectors ("d1_hard_r48", default "ens_r32", "ens_r48")
    projs = {}
    for p in PROTS:
        Fd = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_d1, p)
        Fl = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_sk06, p)
        Fh = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_sk17, p)
        projs[p] = {
            "d1_hard_r48": rp.build_robust_pperp(Fd, preset="d1_hard_r48"),
            "ens_r32": rp.build_robust_pperp(Fd, preset=rp.DEFAULT_PRESET, F_skull_low=Fl, F_skull_high=Fh),
            "ens_r48": rp.build_robust_pperp(Fd, preset="ens_r48", F_skull_low=Fl, F_skull_high=Fh),
        }

    # Check D1 nl_tang_0.25 J_pos_plus_zprop (r=48) median across 5 draws
    def _load_pert(cond, pfx, di):
        k1, k2 = f"{GEOM}_{cond}_{pfx}_d{di}_U1", f"{GEOM}_{cond}_{pfx}_d{di}_U2"
        for st in (pert_e, pert_p):
            if k1 in st and k2 in st:
                return st[k1], st[k2]
        raise KeyError(k1)

    def _pert_proj_pct(cond, base, pfx, prot, proj_spec):
        v1b = fvm.extract_all_protocols(base["U1"], {prot: protos[prot]})[prot]
        v2b = fvm.extract_all_protocols(base["U2"], {prot: protos[prot]})[prot]
        n2 = float(np.linalg.norm(v2b))
        vals = []
        for di in range(5):
            U1p, U2p = _load_pert(cond, pfx, di)
            v1p = fvm.extract_all_protocols(U1p, {prot: protos[prot]})[prot]
            v2p = fvm.extract_all_protocols(U2p, {prot: protos[prot]})[prot]
            ddv = calibrate_ci_complex(v1p, v2p, v1b, v2b)["ddv_fd_c"]
            vals.append(100.0 * float(np.linalg.norm(proj_spec.apply(ddv))) / n2)
        return np.array(vals)

    def _lesion_proj_pct(U1l, U2l, prot, proj_spec):
        v1l = fvm.extract_all_protocols(U1l, {prot: protos[prot]})[prot]
        v2l = fvm.extract_all_protocols(U2l, {prot: protos[prot]})[prot]
        n2 = float(np.linalg.norm(v2_r[prot]))
        ddv = calibrate_ci_complex(v1l, v2l, v1_r[prot], v2_r[prot])["ddv_fd_c"]
        raw = 100.0 * float(np.linalg.norm(ddv)) / n2
        pr_ = 100.0 * float(np.linalg.norm(proj_spec.apply(ddv))) / n2
        return raw, pr_, 100.0 * pr_ / raw

    d1_t025_opp8 = _pert_proj_pct("D1_matched", b_d1, "tang025", "opp_unique_d8", projs["opp_unique_d8"]["d1_hard_r48"])
    d1_t025_med = float(np.median(d1_t025_opp8))

    # Check default "ens_r32" skull_0.5x tang 0.25 SAR (mean of sig/art ratios matching stage3d!) and midp_r40 gbm_flat retention
    checks = []

    def _add_check(name, got, ref, tol_rel_pct=0.5):
        rel = abs(got - ref) / max(abs(ref), 1e-30) * 100.0
        ok = rel <= tol_rel_pct
        checks.append({"check": name, "got": got, "ref": ref, "rel_diff_pct": rel, "pass": bool(ok)})
        log(f"  [{'PASS' if ok else 'FAIL'}] {name}: got={got:.8g}, ref={ref:.8g}, rel_diff={rel:.5f}%")

    _add_check("G2a opp8 30ctr hem_wmscaled fdC_sub_pct (FRESH src.fvm3d_cem)", fdC_fresh, 0.03332097223513275)
    _add_check("G2a opp8 30ctr hem_wmscaled fdC_sub_pct (cached)", m_cache_opp8["fdC_sub_pct"], 0.03332097223513275)
    _add_check("G2a opp8 D1 nl_tang_0.25 d1_hard_r48 med (%)", d1_t025_med, 0.0005244637881781802)

    for p, sar_ref, ret_ref in (
        ("opp_unique_d8", 8.616531716785207, 54.11166963068448),
        ("skip5_d6", 7.652020684089306, 54.21210485000000),  # refined below from CSV
    ):
        # Load exact ref from stage3d CSV
        df_s3d_mc = pd.read_csv(REPO_DIR / "eit_audit/stage3d_robust_pperp_faults/results/expA_multicond_pperp.csv")
        df_s3d_ret = pd.read_csv(REPO_DIR / "eit_audit/stage3d_robust_pperp_faults/results/expA_lesion_retention.csv")
        r_mc = df_s3d_mc[(df_s3d_mc.protocol == p) & (df_s3d_mc.condition == "skull_0.5x") & (df_s3d_mc.perturbation == "tang025") & (df_s3d_mc.proj_name == "Ens_SVD_r32")].iloc[0]
        r_ret = df_s3d_ret[(df_s3d_ret.protocol == p) & (df_s3d_ret.location == "30midp_r40") & (df_s3d_ret.pathology == "gbm_rasool_solid_flat_er15") & (df_s3d_ret.proj_name == "Ens_SVD_r32")].iloc[0]

        _, hem30c_p, _ = _lesion_proj_pct(
            ctr_store["G2a_D1_30ctr_hem_clot_yang16_cd_wmscaled_U1"],
            ctr_store["G2a_D1_30ctr_hem_clot_yang16_cd_wmscaled_U2"],
            p, projs[p]["ens_r32"],
        )
        arts = _pert_proj_pct("skull_0.5x", b_sk05, "tang025", p, projs[p]["ens_r32"])
        sar_mean = float(np.mean(hem30c_p / arts))
        _, _, midp_ret = _lesion_proj_pct(
            rob_store["G2a_D1_30midp_gbm_rasool_solid_flat_er15_U1"],
            rob_store["G2a_D1_30midp_gbm_rasool_solid_flat_er15_U2"],
            p, projs[p]["ens_r32"],
        )
        _add_check(f"G2a {p} ens_r32 skull_0.5x tang025 SAR_mean", sar_mean, float(r_mc["sar_hem30c_mean"]))
        _add_check(f"G2a {p} ens_r32 midp_r40 gbm_flat ret_pct", midp_ret, float(r_ret["retention_pct"]))

    all_pass = all(c["pass"] for c in checks) and nb_3888["pass"] and all(v["pass"] for v in cyc.values())

    # 9. Timing plan for Step 1 (Exp A) + Step 2 (Exp B & C)
    # Reuse 36 test_ID + 18 test_OOD from _cache_loc_stress_expB_tests.npz?
    # Note: we must check disjointness vs new train=4000/val=800! We will sample train/val avoiding cached test coords!
    n_new_id = 64 - 36  # 28 extra
    n_new_ood = 36 - 18  # 18 extra
    n_new_pairs = n_new_id + n_new_ood  # 46 new nonlinear pairs = 92 solves
    est_nl_min = n_new_pairs * t_pair_warm / 60.0
    est_fresh_all_min = (64 + 36) * t_pair_warm / 60.0
    est_step2_min = 6.0  # MW-Born 4000/800 + classical + TinyGN + MLP + CircCNN_tiny + drift on 2-core CPU

    # Decide plan: keep full 64/36 if est_nl_min + est_step2_min <= 30 min, else trim proportionally
    if est_nl_min + est_step2_min <= 30.0:
        plan_n_id, plan_n_ood, plan_reuse = 64, 36, True
    else:
        max_new_pairs = max(0, int((24.0 * 60.0) / max(t_pair_warm, 1.0)))
        add_id = min(28, int(max_new_pairs * 0.6))
        add_ood = min(18, (max_new_pairs - add_id) // 3 * 3)
        plan_n_id = 36 + (add_id // 3) * 3
        plan_n_ood = 18 + add_ood
        plan_reuse = True

    plan = {
        "n_train_mw_born": 4000,
        "n_val_mw_born": 800,
        "n_test_id": plan_n_id,
        "n_test_ood": plan_n_ood,
        "reuse_cached_loc_stress_tests": plan_reuse,
        "n_cached_id": 36,
        "n_cached_ood": 18,
        "n_new_id_solves_pairs": plan_n_id - 36,
        "n_new_ood_solves_pairs": plan_n_ood - 18,
        "t_warm_pair_s": round(t_pair_warm, 2),
        "est_new_nl_solves_min": round((plan_n_id - 36 + plan_n_ood - 18) * t_pair_warm / 60.0, 2),
        "est_if_all_100_fresh_min": round(est_fresh_all_min, 2),
        "est_total_min": round((plan_n_id - 36 + plan_n_ood - 18) * t_pair_warm / 60.0 + est_step2_min, 2),
    }
    log(f"Timing plan: {json.dumps(plan)}")
    log(f"STEP 0 OVERALL: {'ALL_PASS' if all_pass else 'FAIL'} (wall={time.perf_counter()-t0:.2f}s)")

    out_json = {
        "stage": "STAGE3C_PHASE3C_3D_TINYML_STEP0",
        "packages": pkg_vers,
        "signatures": sigs,
        "mesh_md5": got_md5,
        "cyclic_equivariance": cyc,
        "numba_vs_scipy_synthetic": nb_syn,
        "numba_vs_scipy_3888381_1rhs": nb_3888,
        "warm_pair_probe": {
            "t_pair_s": round(t_pair_warm, 3),
            "f1": st1_h,
            "f2": st2_h,
        },
        "parity_checks": checks,
        "all_pass": bool(all_pass),
        "timing_plan": plan,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (RES_DIR / "step0_parity_gate.json").write_text(json.dumps(out_json, indent=2))
    (LOG_DIR / "step0_plan.txt").write_text("\n".join(lines) + "\n")

    if not all_pass:
        raise SystemExit("ABORTING: Step 0 parity gate FAILED (>0.5% relative deviation)!")


if __name__ == "__main__":
    main()
