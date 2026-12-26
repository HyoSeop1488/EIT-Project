"""Shared helpers for Stage 3B-Explore-Comp3D (read-only reuse of stage3b_explore_fdeit3d & src/)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pyeit.eit.protocol as protocol_mod

REPO_DIR = Path("/content/EIT-Project")
PRIOR_FDEIT3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "scripts"
CACHE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
OUT_DIR = REPO_DIR / "eit_audit" / "stage3b_explore_comp3d"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
LOG_DIR = OUT_DIR / "logs"

for _p in (str(REPO_DIR), str(PRIOR_FDEIT3D_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fvm3d_complex import (  # noqa: E402
    PRIOR_STEP2_JSON,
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
PROT_TARGET = ("adj_d1", "skip5_d6", "opp_unique_d8")
PROT_ALL = ("adj_d1", "skip5_d6", "opp_unique_d8", "hybrid_full")
GEOMS = ("G1", "G2a", "G2b")


def make_geom_coords(name: str) -> Tuple[np.ndarray, np.ndarray, str]:
    th = np.arange(16) * (2.0 * np.pi / 16.0)
    if name == "G1":
        return th, np.full(16, Z_BELT_MM), "1-ring z=56mm"
    if name == "G2a":
        return th, np.array([44.0 if i % 2 == 0 else 68.0 for i in range(16)]), "2-ring 8+8 z=44/68mm (dz=24mm)"
    if name == "G2b":
        return th, np.array([36.0 if i % 2 == 0 else 76.0 for i in range(16)]), "2-ring 8+8 z=36/76mm (dz=40mm)"
    raise ValueError(f"Unknown geometry: {name}")


def load_grid_and_diel():
    diel = load_dielectric_config()
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    d4 = np.load(CACHE_DIR / "_cache_vox4mm.npz")
    grid = build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    return grid, diel, s2["inclusion_placements"]


def warmup_solver(grid, gam, patches, z_l):
    A = assemble_fvm_cem_complex(grid, gam, patches, z_l)
    try:
        solve_ssor_cocg_fast(A, grid.n_act, 16, omega=OMEGA, maxiter=2)
    except Exception:
        pass


def load_or_build_baselines(grid, diel, need_extra: bool = True) -> Dict[Tuple[str, str, str], Dict]:
    """Load cached D1/D2/flat_z baselines for G1, G2a, G2b; compute & cache missing ones."""
    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]
    gam_d1_1 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 0, f1, eps0)
    gam_d1_2 = make_bg_gamma_active(grid.act_labels, diel["bg_d1"], 1, f2, eps0)
    gam_d2_1 = make_bg_gamma_active(grid.act_labels, diel["bg_d2"], 0, f1, eps0)
    gam_d2_2 = make_bg_gamma_active(grid.act_labels, diel["bg_d2"], 1, f2, eps0)

    g1c = np.load(CACHE_DIR / "_cache_g1_baselines.npz")
    g2c = np.load(CACHE_DIR / "_cache_g2_baselines.npz")

    extra_path = CACHE_DIR / "_cache_comp3d_extra_baselines.npz"
    extra = dict(np.load(extra_path)) if extra_path.exists() else {}
    dirty = False
    warmed = False

    def _solve_pair(key_prefix, gname, gam1, gam2, z1, z2, x0_1, x0_2):
        nonlocal dirty, warmed
        kU1, kX1, kU2, kX2 = f"{key_prefix}_U1", f"{key_prefix}_X1", f"{key_prefix}_U2", f"{key_prefix}_X2"
        if kU1 in extra and kX1 in extra and kU2 in extra and kX2 in extra:
            return extra[kU1], extra[kX1], extra[kU2], extra[kX2]
        th, zs, _ = make_geom_coords(gname)
        patches, _ = build_smooth_electrodes(grid, th, zs, 5.0, 5.0, diel["a_elec_m2"])
        if not warmed:
            warmup_solver(grid, gam1, patches, z1)
            warmed = True
        A1 = assemble_fvm_cem_complex(grid, gam1, patches, z1)
        U1, X1, st1 = solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, x0_mat=x0_1, rtol=RTOL)
        A2 = assemble_fvm_cem_complex(grid, gam2, patches, z2)
        U2, X2, st2 = solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=OMEGA, x0_mat=x0_2, rtol=RTOL)
        print(
            f"  [baseline {key_prefix}] f1={st1['solve_time_s']:.2f}s(it={st1['max_iters']},res={st1['max_rel_res']:.2e}) | "
            f"f2={st2['solve_time_s']:.2f}s(it={st2['max_iters']},res={st2['max_rel_res']:.2e})",
            flush=True,
        )
        assert st1["max_rel_res"] <= 1e-9 and st2["max_rel_res"] <= 1e-9
        extra[kU1], extra[kX1], extra[kU2], extra[kX2] = U1, X1, U2, X2
        dirty = True
        return U1, X1, U2, X2

    bases: Dict[Tuple[str, str, str], Dict] = {
        ("G1", "D1", "yang_z"): {
            "U1": g1c["U_d1_1"], "X1": g1c["X_d1_1"], "U2": g1c["U_d1_2"], "X2": g1c["X_d1_2"],
            "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2,
        },
        ("G1", "D1", "flat_z"): {
            "U1": g1c["U_f_1"], "X1": g1c["X_f_1"], "U2": g1c["U_f_2"], "X2": g1c["X_f_2"],
            "z1": diel["z_flat"], "z2": diel["z_flat"], "gam1": gam_d1_1, "gam2": gam_d1_2,
        },
        ("G1", "D2", "yang_z"): {
            "U1": g1c["U_d2_1"], "X1": None, "U2": g1c["U_d2_2"], "X2": None,
            "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d2_1, "gam2": gam_d2_2,
        },
        ("G2a", "D1", "yang_z"): {
            "U1": g2c["G2a_U1"], "X1": g2c["G2a_X1"], "U2": g2c["G2a_U2"], "X2": g2c["G2a_X2"],
            "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2,
        },
        ("G2b", "D1", "yang_z"): {
            "U1": g2c["G2b_U1"], "X1": g2c["G2b_X1"], "U2": g2c["G2b_U2"], "X2": g2c["G2b_X2"],
            "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d1_1, "gam2": gam_d1_2,
        },
    }

    if need_extra:
        for gn in ("G2a", "G2b"):
            b_y = bases[(gn, "D1", "yang_z")]
            U1, X1, U2, X2 = _solve_pair(f"{gn}_D1_flat", gn, gam_d1_1, gam_d1_2, diel["z_flat"], diel["z_flat"], b_y["X1"], b_y["X2"])
            bases[(gn, "D1", "flat_z")] = {
                "U1": U1, "X1": X1, "U2": U2, "X2": X2,
                "z1": diel["z_flat"], "z2": diel["z_flat"], "gam1": gam_d1_1, "gam2": gam_d1_2,
            }
            U1d, X1d, U2d, X2d = _solve_pair(f"{gn}_D2_yang", gn, gam_d2_1, gam_d2_2, diel["z_yang_10k"], diel["z_yang_100k"], b_y["X1"], b_y["X2"])
            bases[(gn, "D2", "yang_z")] = {
                "U1": U1d, "X1": X1d, "U2": U2d, "X2": X2d,
                "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"], "gam1": gam_d2_1, "gam2": gam_d2_2,
            }
        if dirty:
            np.savez(extra_path, **extra)
            print(f"  Saved extra baselines cache -> {extra_path}", flush=True)
    return bases


def build_adjoint_jacobians_all(
    grid,
    gam: np.ndarray,
    X_sol: np.ndarray,
    th_rad: Sequence[float],
    zs_mm: Sequence[float],
    z_l: complex | Sequence[complex],
    a_elec_m2: float,
    sigma_t: float = 5.0,
    sigma_z: float = 5.0,
    h_th: float = 1e-4,
    h_z: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (J_th, J_ax, J_zl) each shape (16, 16, 16) complex128 via A = A^T adjoint.

    - J_th[l] = dU / d(theta_l [rad])          (2nd-order central FD on smooth patch weights)
    - J_ax[l] = dU / d(z_axial_l [mm])         (2nd-order central FD on smooth patch weights)
    - J_zl[l] = dU / d(z_contact_l [Ohm*m^2])  (EXACT ANALYTIC: dge/dz_l = -ge^2 / areas)
    """
    n_act = grid.n_act
    h_m = grid.h_m
    z_vec = np.full(16, z_l, dtype=np.complex128) if np.ndim(z_l) == 0 else np.asarray(z_l, dtype=np.complex128)

    J_th = np.zeros((16, 16, 16), dtype=np.complex128)
    J_ax = np.zeros((16, 16, 16), dtype=np.complex128)
    J_zl = np.zeros((16, 16, 16), dtype=np.complex128)

    # Analytic J_zl at nominal patch
    nom_patches, _ = build_smooth_electrodes(grid, th_rad, zs_mm, sigma_t, sigma_z, a_elec_m2)

    def _elec_dge_pos(l: int, eps_t: float = 0.0, eps_z: float = 0.0):
        th_val = float(th_rad[l])
        z_val = float(zs_mm[l])
        p_plus, _ = build_smooth_electrodes(grid, [th_val + eps_t], [z_val + eps_z], sigma_t, sigma_z, a_elec_m2)
        p_minus, _ = build_smooth_electrodes(grid, [th_val - eps_t], [z_val - eps_z], sigma_t, sigma_z, a_elec_m2)
        cp, ap = p_plus[0]
        cm, am = p_minus[0]
        all_c = np.unique(np.concatenate([cp, cm]))
        idx = {int(c): k for k, c in enumerate(all_c)}
        da = np.zeros(len(all_c), dtype=np.float64)
        for c, a in zip(cp, ap):
            da[idx[int(c)]] += a
        for c, a in zip(cm, am):
            da[idx[int(c)]] -= a
        denom = 2.0 * (eps_t if eps_t > 0 else eps_z)
        dge = (da / denom) / (z_vec[l] + 0.5 * h_m / gam[all_c])
        return all_c, dge

    for l in range(16):
        u_idx = n_act + l
        # Tangential
        cs, dge = _elec_dge_pos(l, eps_t=h_th, eps_z=0.0)
        diff = X_sol[cs, :] - X_sol[u_idx:u_idx + 1, :]
        J_th[l] = -(diff.T * dge[None, :]) @ diff
        # Axial
        cs, dge = _elec_dge_pos(l, eps_t=0.0, eps_z=h_z)
        diff = X_sol[cs, :] - X_sol[u_idx:u_idx + 1, :]
        J_ax[l] = -(diff.T * dge[None, :]) @ diff
        # Contact impedance (EXACT ANALYTIC: dge/dz_l = -ge^2 / areas; minus sign cancels with adjoint minus!)
        c_nom, a_nom = nom_patches[l]
        ge_nom = a_nom / (z_vec[l] + 0.5 * h_m / gam[c_nom])
        neg_dge_dz = (ge_nom * ge_nom) / a_nom  # + ge^2 / areas
        diff_n = X_sol[c_nom, :] - X_sol[u_idx:u_idx + 1, :]
        J_zl[l] = (diff_n.T * neg_dge_dz[None, :]) @ diff_n

    return J_th, J_ax, J_zl


def touching_mask(protos_dict: Dict, pname: str, bad_el: int = 0) -> np.ndarray:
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


def extract_drive_voltages(U_mat: np.ndarray, protos_dict: Dict, pname: str) -> np.ndarray:
    """Extract 2-wire drive-pair potential drop V_drive = (U[a,a]-U[a,b]) - (U[b,a]-U[b,b]) for each excitation."""
    out = []
    for p in protos_dict[pname]:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        for a, b in ex:
            out.append((U_mat[a, a] - U_mat[a, b]) - (U_mat[b, a] - U_mat[b, b]))
    return np.asarray(out, dtype=np.complex128)


def extract_all_drive_16(U_mat: np.ndarray) -> np.ndarray:
    """All 16 single-electrode self-potentials relative to zero-sum reference: U_mat[l, l]."""
    return np.diag(U_mat).astype(np.complex128, copy=True)


def extract_upper_tri_bipolar_self(U_mat: np.ndarray) -> np.ndarray:
    """Full 120-channel unique bipolar matrix including drive-electrode self pairs (a < b): U[a,a]+U[b,b]-U[a,b]-U[b,a]."""
    vals = []
    for a in range(16):
        for b in range(a + 1, 16):
            vals.append(U_mat[a, a] + U_mat[b, b] - U_mat[a, b] - U_mat[b, a])
    return np.asarray(vals, dtype=np.complex128)


def load_or_solve_lesions(
    grid,
    diel,
    locs2: Dict,
    bases: Dict,
    geom_list: Sequence[str] = GEOMS,
    diam_list: Sequence[int] = (20, 30),
    loc_list: Sequence[str] = ("center", "front", "left_Y+"),
    path_list: Sequence[str] = ("glioblastoma_disp", "hemorrhage_clotted", "vasogenic_edema"),
) -> Dict[Tuple[str, int, str, str], Tuple[np.ndarray, np.ndarray]]:
    """Solve & cache U1, U2 (16x16 complex128) for requested D1 yang_z lesions."""
    cache_path = CACHE_DIR / "_cache_comp3d_lesions.npz"
    store = dict(np.load(cache_path)) if cache_path.exists() else {}
    f1, f2, eps0 = diel["f1_hz"], diel["f2_hz"], diel["eps0"]
    dirty = False
    warmed = False
    out: Dict[Tuple[str, int, str, str], Tuple[np.ndarray, np.ndarray]] = {}

    def _cxyz(diam, loc):
        key_d = "20mm" if diam in (20, 30) else f"{diam}mm"
        return locs2[key_d][loc]["center_mm"] + [56.0]

    t0 = time.perf_counter()
    n_new = 0
    for gn in geom_list:
        b = bases[(gn, "D1", "yang_z")]
        th, zs, _ = make_geom_coords(gn)
        patches, _ = build_smooth_electrodes(grid, th, zs, 5.0, 5.0, diel["a_elec_m2"])
        for diam in diam_list:
            for loc in loc_list:
                mask = make_sphere_mask_brain(grid, _cxyz(diam, loc), float(diam))
                for pn in path_list:
                    k1 = f"{gn}_{diam}_{loc}_{pn}_U1"
                    k2 = f"{gn}_{diam}_{loc}_{pn}_U2"
                    if k1 in store and k2 in store:
                        out[(gn, diam, loc, pn)] = (store[k1], store[k2])
                        continue
                    if not warmed:
                        warmup_solver(grid, b["gam1"], patches, b["z1"])
                        warmed = True
                    (s1, e1), (s2v, e2v) = diel["pathologies"][pn]
                    g1 = b["gam1"].copy(); g1[mask] = admittivity(s1, e1, f1, eps0)
                    g2 = b["gam2"].copy(); g2[mask] = admittivity(s2v, e2v, f2, eps0)
                    A1 = assemble_fvm_cem_complex(grid, g1, patches, b["z1"])
                    U1, _, st1 = solve_ssor_cocg_fast(A1, grid.n_act, 16, omega=OMEGA, x0_mat=b["X1"], rtol=RTOL)
                    A2 = assemble_fvm_cem_complex(grid, g2, patches, b["z2"])
                    U2, _, st2 = solve_ssor_cocg_fast(A2, grid.n_act, 16, omega=OMEGA, x0_mat=b["X2"], rtol=RTOL)
                    assert st1["max_rel_res"] <= 1e-9 and st2["max_rel_res"] <= 1e-9
                    store[k1] = U1
                    store[k2] = U2
                    out[(gn, diam, loc, pn)] = (U1, U2)
                    dirty = True
                    n_new += 2
                    print(
                        f"  [lesion {gn:3s} {diam}mm {loc:7s} {pn[:8]}] f1={st1['solve_time_s']:.1f}s(it={st1['max_iters']}) "
                        f"f2={st2['solve_time_s']:.1f}s(it={st2['max_iters']}) | tot_new={n_new} ({time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
        if dirty:
            np.savez(cache_path, **store)
            dirty = False
    return out
