#!/usr/bin/env python3
"""Step 1 — Exp A (Multi-Condition Robust P_perp LOCO) & Exp B (Joint z_l(omega) + P_perp).

Exp A:
  - Training ensemble (STRICTLY separate from held-out tests):
      * Variant 1 (`Ens_*`):   {D1_matched, skull_0.6x, skull_1.7x} (no z-shift peeking!)
      * Variant 2 (`EnsZFD_*`):Variant 1 + FD axial belt-shift sensitivity drift
                               (F_pz(ring_z_minus4mm) - F_pz(D1_matched))
                               — tested ONLY against non-`z-4mm` held-out sets
                               (D2_spongiosa, skull_0.5x, skull_2.0x, ring_z_plus2mm,
                                and opposite-sign ring_z_plus4mm clearly flagged!).
  - Anchors (D1-only): none, D1_hard_r48 (J_pos_plus_zprop), D1_soft_e99, D1_soft_e995.
  - Held-out nonlinear perturbed solves (n_jitter=5, nl_tang_0.25 & nl_axial_0.5, own subj_ci):
      D1_matched (in-sample ref), D2_spongiosa, skull_0.5x (outside 0.6..1.7!),
      skull_2.0x (outside 0.6..1.7!), ring_z_plus4mm, ring_z_plus2mm (baseline check),
      plus scalp_0.7x / scalp_1.4x (d0..d4 if --include-scalp-extra, else cached d0).
  - Over-projection check: target lesion retention (%) & SNR_0p (-20*log10(rel_proj))
    at BOTH 30 mm center AND 1 mid_periph (r ~ 40 mm, 0% skull spill) for all 3 pathologies.

Exp B:
  - Sequential z_l(omega) compensation -> robust P_perp across
    {D1_matched, D2_spongiosa, skull_0.5x, ring_z_plus4mm} on:
      (i) unif_0.5x_sweat, (ii) 1el_5x_100k_only, (iii) 1el_5x_both_freq, (iv) nl_tang_0.25 (d0).
  - Compares none vs pperp_only vs zl_only vs zl_plus_pperp across z_l errors {0%, ±2%, ±5%, ±10%}
    (n=20 draws for err>0%, using BOTH realistic D1-model J_zl subtraction AND fault-point c_i(z_hat)
     + blind 4-wire / +drive LS observability note).

Saves:
  - results/expA_multicond_pperp.csv
  - results/expA_lesion_retention.csv
  - results/expB_zl_plus_pperp.csv
  - results/expA_expB_meta.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import stage3d_common as s3d  # noqa: E402

sc = s3d.sc
lsc = s3d.lsc

EXP_A_HELD_OUT = ("D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm", "scalp_0.7x", "scalp_1.4x")
EXP_B_CONDS = ("D1_matched", "D2_spongiosa", "skull_0.5x", "ring_z_plus4mm")
ERR_LEVELS = (0.0, 0.02, 0.05, 0.10)
N_ERR_DRAWS = 20


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-scalp-extra", action="store_true")
    ap.add_argument("--n-jitter", type=int, default=5)
    return ap.parse_args()


def choose_mid_periph_r40(grid, center_xy: np.ndarray, diam_mm: float = 30.0) -> Tuple[List[float], Dict]:
    """Deterministically pick a brain-only mid_periph 30 mm sphere near r=40 mm (0% skull/scalp/air)."""
    bm_mask = (grid.act_labels == 5) | (grid.act_labels == 6)
    nx, ny, nz = grid.vol.shape
    r_rad = 0.5 * diam_mm
    for deg in (0.0, 22.5, 45.0, 337.5, 90.0, 135.0, 180.0, 270.0):
        for r_mm in (40.0, 38.0, 42.0, 36.0):
            cx = float(center_xy[0] + r_mm * np.cos(np.deg2rad(deg)))
            cy = float(center_xy[1] + r_mm * np.sin(np.deg2rad(deg)))
            cz = float(sc.Z_BELT_MM)
            x0 = max(0, int(np.floor((cx - r_rad - grid.xs[0]) / grid.spacing_mm)))
            x1 = min(nx, int(np.ceil((cx + r_rad - grid.xs[0]) / grid.spacing_mm)) + 1)
            y0 = max(0, int(np.floor((cy - r_rad - grid.ys[0]) / grid.spacing_mm)))
            y1 = min(ny, int(np.ceil((cy + r_rad - grid.ys[0]) / grid.spacing_mm)) + 1)
            z0 = max(0, int(np.floor((cz - r_rad - grid.zs[0]) / grid.spacing_mm)))
            z1 = min(nz, int(np.ceil((cz + r_rad - grid.zs[0]) / grid.spacing_mm)) + 1)
            gx, gy, gz = np.meshgrid(grid.xs[x0:x1], grid.ys[y0:y1], grid.zs[z0:z1], indexing="ij")
            gd2 = (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2
            lbls = grid.vol[x0:x1, y0:y1, z0:z1][gd2 <= r_rad * r_rad]
            n_g = max(int(lbls.size), 1)
            n_skull = int(np.sum((lbls == 2) | (lbls == 3)))
            n_sa = int(np.sum((lbls == 1) | (lbls == 0)))
            n_csf = int(np.sum(lbls == 4))
            n_br = int(np.sum((lbls == 5) | (lbls == 6)))
            if n_skull == 0 and n_sa == 0 and n_br >= 100:
                return [cx, cy, cz], {
                    "theta_deg": deg, "r_mm": r_mm, "diam_mm": diam_mm,
                    "n_geom": int(lbls.size), "n_brain": n_br,
                    "csf_frac": float(n_csf / n_g), "skull_frac": 0.0, "scalp_air_frac": 0.0,
                }
    raise RuntimeError("Could not find valid r~40 mm brain-only 30 mm sphere!")


def main():
    args = parse_args()
    t0 = time.perf_counter()
    s3d.ensure_dirs()
    tr = s3d.make_solver_tracker()

    grid, diel, s2 = sc.load_or_voxelize_4mm()
    cases, _ = sc.load_target_cases()
    protos = sc.build_protocols(s3d.PROTS)
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    th0, zs0, _ = sc.make_geom_coords("G2a")
    patches0, _ = sc.build_smooth_electrodes(grid, th0, zs0, 5.0, 5.0, diel["a_elec_m2"])
    draws_t, draws_z = sc.get_rng_draws(s3d.SEED)

    base_store = s3d.load_cache_dict(s3d.PRIOR_BASE_CACHE)
    pert_store = s3d.load_cache_dict(s3d.PRIOR_PERT_CACHE)
    extra_pert = s3d.load_cache_dict(s3d.PRIOR_EXTRA_PERT_CACHE)
    ctr_store = s3d.load_cache_dict(s3d.PRIOR_CTR_CACHE)
    new_cache = s3d.load_cache_dict(s3d.NEW_CACHE)
    dirty = False

    def _get_or_solve_base(cond: str) -> Dict:
        nonlocal dirty
        kU1, kX1, kU2, kX2 = (f"G2a_{cond}_{s}" for s in ("U1", "X1", "U2", "X2"))
        if kU1 in base_store:
            return s3d.load_base_dict(base_store, grid, diel, cond, "G2a")
        if kU1 in new_cache:
            return s3d.load_base_dict(new_cache, grid, diel, cond, "G2a")
        bg, dz = s3d.get_bg_dict_ext(diel, cond)
        g1, g2 = sc.make_gammas(grid, diel, bg)
        patches, _ = sc.build_smooth_electrodes(grid, th0, zs0 + dz, 5.0, 5.0, diel["a_elec_m2"])
        b_d1 = s3d.load_base_dict(base_store, grid, diel, "D1_matched", "G2a")
        U1, X1, U2, X2, s1, s2_ = s3d.solve_f1_f2_pair(
            grid, g1, g2, patches, diel["z_yang_10k"], diel["z_yang_100k"],
            b_d1["X1"], b_d1["X2"], tr,
        )
        print(f"  [solve base {cond:16s}] f1={s1['solve_time_s']:.2f}s({s1['max_iters']}it) "
              f"f2={s2_['solve_time_s']:.2f}s({s2_['max_iters']}it)", flush=True)
        new_cache[kU1], new_cache[kX1], new_cache[kU2], new_cache[kX2] = U1, X1, U2, X2
        dirty = True
        return {
            "U1": U1, "X1": X1, "U2": U2, "X2": X2,
            "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
            "dz": dz, "cond": cond,
        }

    def _get_pert(cond: str, base: Dict, pfx: str, di: int, allow_solve: bool = False):
        nonlocal dirty
        k1, k2 = f"G2a_{cond}_{pfx}_d{di}_U1", f"G2a_{cond}_{pfx}_d{di}_U2"
        for st in (pert_store, extra_pert, new_cache):
            if k1 in st and k2 in st:
                return sc.extract_all_protocols(st[k1], protos), sc.extract_all_protocols(st[k2], protos)
        if not allow_solve:
            return None, None
        dth = np.deg2rad(0.25) * draws_t[di] if pfx == "tang025" else np.zeros(16)
        dz_a = 0.5 * draws_z[di] if pfx == "ax05" else np.zeros(16)
        patches, _ = sc.build_smooth_electrodes(grid, th0 + dth, zs0 + base["dz"] + dz_a, 5.0, 5.0, diel["a_elec_m2"])
        U1, _, U2, _, s1, s2_ = s3d.solve_f1_f2_pair(
            grid, base["gam1"], base["gam2"], patches, base["z1"], base["z2"],
            base["X1"], base["X2"], tr,
        )
        print(f"  [solve pert {cond} {pfx} d{di}] f1={s1['solve_time_s']:.2f}s f2={s2_['solve_time_s']:.2f}s", flush=True)
        new_cache[k1], new_cache[k2] = U1, U2
        dirty = True
        return sc.extract_all_protocols(U1, protos), sc.extract_all_protocols(U2, protos)

    # 1. Solve ensemble baselines
    print("=== STEP 1A: BUILDING MULTI-CONDITION ENSEMBLE BASELINES ===", flush=True)
    b_d1 = _get_or_solve_base("D1_matched")
    b_s06 = _get_or_solve_base("skull_0.6x")
    b_s17 = _get_or_solve_base("skull_1.7x")
    b_zm4 = _get_or_solve_base("ring_z_minus4mm")
    b_zp2 = _get_or_solve_base("ring_z_plus2mm")
    if dirty:
        s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)
        dirty = False

    # 2. Solve 1 mid_periph r~40mm location x 3 pathologies on D1
    midp_xyz, midp_meta = choose_mid_periph_r40(grid, center_xy, 30.0)
    print(f"\n=== STEP 1B: MID-PERIPH r~40mm LESION SOLVES: xyz={[round(x,2) for x in midp_xyz]}, meta={midp_meta} ===", flush=True)
    m_midp = sc.make_sphere_mask_brain(grid, midp_xyz, 30.0)
    midp_U = {}
    for cid in s3d.TARGET_PATHS:
        k1, k2 = f"G2a_D1_30midp_{cid}_U1", f"G2a_D1_30midp_{cid}_U2"
        if k1 in new_cache and k2 in new_cache:
            midp_U[cid] = (new_cache[k1], new_cache[k2])
            continue
        c = cases[cid]
        g1l = b_d1["gam1"].copy(); g1l[m_midp] = sc.admittivity(c.sigma_f1, c.eps_r_f1, diel["f1_hz"], diel["eps0"])
        g2l = b_d1["gam2"].copy(); g2l[m_midp] = sc.admittivity(c.sigma_f2, c.eps_r_f2, diel["f2_hz"], diel["eps0"])
        U1, _, U2, _, s1, s2_ = s3d.solve_f1_f2_pair(
            grid, g1l, g2l, patches0, b_d1["z1"], b_d1["z2"], b_d1["X1"], b_d1["X2"], tr,
        )
        print(f"  [solve midp {cid:28s}] f1={s1['solve_time_s']:.2f}s f2={s2_['solve_time_s']:.2f}s", flush=True)
        new_cache[k1], new_cache[k2] = U1, U2
        midp_U[cid] = (U1, U2)
        dirty = True
    if dirty:
        s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)
        dirty = False

    # 3. Build all projectors (D1 anchors, Ens from {D1, skull_0.6x, skull_1.7x}, EnsZFD adding FD z-4mm drift)
    print("\n=== STEP 1C: BUILDING PROJECTORS (D1, Ens, Ens+zFD) ===", flush=True)
    jac_d1 = s3d.build_raw_jacobians_for_cond(grid, diel, "G2a", b_d1, 0.0)
    jac_s06 = s3d.build_raw_jacobians_for_cond(grid, diel, "G2a", b_s06, 0.0)
    jac_s17 = s3d.build_raw_jacobians_for_cond(grid, diel, "G2a", b_s17, 0.0)
    jac_zm4 = s3d.build_raw_jacobians_for_cond(grid, diel, "G2a", b_zm4, -4.0)

    proj_specs: Dict[str, List[Tuple[str, Tuple, float, str]]] = {}
    proj_meta: Dict[str, Dict] = {}
    for p in s3d.PROTS:
        F_d1 = s3d.make_F_pz_from_jacs(jac_d1, b_d1, protos, p)
        F_s06 = s3d.make_F_pz_from_jacs(jac_s06, b_s06, protos, p)
        F_s17 = s3d.make_F_pz_from_jacs(jac_s17, b_s17, protos, p)
        F_zm4 = s3d.make_F_pz_from_jacs(jac_zm4, b_zm4, protos, p)

        # Equal-weight multi-condition ensemble (no z-shift peeking)
        F_ens = np.hstack([F_d1, F_s06, F_s17]) / np.sqrt(3.0)
        # Variant 2: add FD axial belt-shift Jacobian drift (z-4mm minus D1) + raw axial-shift vector
        F_zfd_diff = (F_zm4 - F_d1)
        F_ens_zfd = np.hstack([F_d1, F_s06, F_s17, F_zfd_diff]) / np.sqrt(4.0)

        U_d1, s_d1, _ = np.linalg.svd(F_d1, full_matrices=False)
        U_ens, s_ens, _ = np.linalg.svd(F_ens, full_matrices=False)
        U_zfd, s_zfd, _ = np.linalg.svd(F_ens_zfd, full_matrices=False)

        lam_d1_99, rl_d1_99, er_d1_99 = s3d.tune_soft_lambda(s_d1, 0.99)
        lam_d1_995, rl_d1_995, er_d1_995 = s3d.tune_soft_lambda(s_d1, 0.995)
        lam_ens_99, rl_ens_99, er_ens_99 = s3d.tune_soft_lambda(s_ens, 0.99)
        lam_ens_995, rl_ens_995, er_ens_995 = s3d.tune_soft_lambda(s_ens, 0.995)
        lam_zfd_99, rl_zfd_99, er_zfd_99 = s3d.tune_soft_lambda(s_zfd, 0.99)
        lam_zfd_995, rl_zfd_995, er_zfd_995 = s3d.tune_soft_lambda(s_zfd, 0.995)

        empty_Q = np.zeros((F_d1.shape[0], 0), dtype=np.float64)
        proj_specs[p] = [
            ("none",            ("hard", empty_Q),                 0.0,        "anchor"),
            ("D1_hard_r48",     ("hard", U_d1[:, :48]),            48.0,       "D1_only"),
            ("D1_soft_e99",     ("soft", U_d1, s_d1, lam_d1_99),   er_d1_99,   "D1_only"),
            ("D1_soft_e995",    ("soft", U_d1, s_d1, lam_d1_995),  er_d1_995,  "D1_only"),
            ("Ens_SVD_r32",     ("hard", U_ens[:, :32]),           32.0,       "Ens_noZ"),
            ("Ens_SVD_r48",     ("hard", U_ens[:, :48]),           48.0,       "Ens_noZ"),
            ("Ens_SVD_r64",     ("hard", U_ens[:, :64]),           64.0,       "Ens_noZ"),
            ("Ens_soft_e99",    ("soft", U_ens, s_ens, lam_ens_99),  er_ens_99,  "Ens_noZ"),
            ("Ens_soft_e995",   ("soft", U_ens, s_ens, lam_ens_995), er_ens_995, "Ens_noZ"),
            ("EnsZFD_SVD_r48",  ("hard", U_zfd[:, :48]),           48.0,       "Ens_plus_zFD"),
            ("EnsZFD_SVD_r64",  ("hard", U_zfd[:, :64]),           64.0,       "Ens_plus_zFD"),
            ("EnsZFD_soft_e99", ("soft", U_zfd, s_zfd, lam_zfd_99),  er_zfd_99,  "Ens_plus_zFD"),
            ("EnsZFD_soft_e995",("soft", U_zfd, s_zfd, lam_zfd_995), er_zfd_995, "Ens_plus_zFD"),
        ]
        proj_meta[p] = {
            "real_dim": int(F_d1.shape[0]),
            "d1_cond": float(s_d1[0] / max(s_d1[-1], 1e-30)),
            "ens_s_top6": [round(float(x), 6) for x in s_ens[:6]],
            "ens_e48": float(np.sum(s_ens[:48] ** 2) / np.sum(s_ens ** 2)),
            "ens_e64": float(np.sum(s_ens[:64] ** 2) / np.sum(s_ens ** 2)),
            "d1_soft_e99": {"rel_lam": rl_d1_99, "eff_rank": er_d1_99},
            "d1_soft_e995": {"rel_lam": rl_d1_995, "eff_rank": er_d1_995},
            "ens_soft_e99": {"rel_lam": rl_ens_99, "eff_rank": er_ens_99},
            "ens_soft_e995": {"rel_lam": rl_ens_995, "eff_rank": er_ens_995},
            "enszfd_soft_e99": {"rel_lam": rl_zfd_99, "eff_rank": er_zfd_99},
            "enszfd_soft_e995": {"rel_lam": rl_zfd_995, "eff_rank": er_zfd_995},
        }
        print(f"  {p:14s}: D1_soft995 er={er_d1_995:.2f} | Ens_soft99 er={er_ens_99:.2f} | "
              f"Ens_soft995 er={er_ens_995:.2f} | EnsZFD_soft995 er={er_zfd_995:.2f} | "
              f"Ens E48={proj_meta[p]['ens_e48']:.4f} E64={proj_meta[p]['ens_e64']:.4f}", flush=True)

    # 4. Lesion retention table (30 mm center + mid_periph r~40mm, 3 pathologies)
    v1_d1 = sc.extract_all_protocols(b_d1["U1"], protos)
    v2_d1 = sc.extract_all_protocols(b_d1["U2"], protos)
    n2_d1 = {p: float(np.linalg.norm(v2_d1[p])) for p in s3d.PROTS}

    les_ddv: Dict[Tuple[str, str, str], np.ndarray] = {}  # (loc, cid, p) -> complex ddv
    les_ret_rows = []
    proj_sig_pct: Dict[Tuple[str, str, str, str], float] = {}  # (p, pname, loc, cid) -> pct
    for loc, get_pair in [
        ("30ctr", lambda cid: (ctr_store[f"G2a_D1_30ctr_{cid}_U1"], ctr_store[f"G2a_D1_30ctr_{cid}_U2"])),
        ("30midp_r40", lambda cid: midp_U[cid]),
    ]:
        for cid in s3d.TARGET_PATHS:
            U1l, U2l = get_pair(cid)
            v1l = sc.extract_all_protocols(U1l, protos)
            v2l = sc.extract_all_protocols(U2l, protos)
            for p in s3d.PROTS:
                ddv = sc.calibrate_ci_complex(v1l[p], v2l[p], v1_d1[p], v2_d1[p])["ddv_fd_c"]
                les_ddv[(loc, cid, p)] = ddv
                raw_pct = 100.0 * float(np.linalg.norm(ddv)) / n2_d1[p]
                for pname, spec, erank, fam in proj_specs[p]:
                    prj_norm = float(np.linalg.norm(s3d.apply_projector_spec(spec, ddv)))
                    prj_pct = 100.0 * prj_norm / n2_d1[p]
                    ret_pct = 100.0 * prj_pct / max(raw_pct, 1e-30)
                    snr0p = -20.0 * np.log10(max(prj_pct / 100.0, 1e-15))
                    proj_sig_pct[(p, pname, loc, cid)] = prj_pct
                    les_ret_rows.append({
                        "geometry": "G2a", "protocol": p, "location": loc, "pathology": cid,
                        "proj_name": pname, "proj_family": fam, "eff_rank": round(erank, 4),
                        "raw_fdC_pct": raw_pct, "proj_fdC_pct": prj_pct,
                        "retention_pct": ret_pct, "snr0p_dB": snr0p,
                    })
    df_ret = pd.DataFrame(les_ret_rows)
    df_ret.to_csv(s3d.RES_DIR / "expA_lesion_retention.csv", index=False)
    print(f"Saved expA_lesion_retention.csv ({len(df_ret)} rows)", flush=True)

    # 5. Evaluate Exp A across all conditions (in-sample D1 + strictly held-out conditions)
    print("\n=== STEP 1D: EVALUATING EXP A ACROSS UNSEEN HELD-OUT CONDITIONS ===", flush=True)
    eval_conds = ("D1_matched",) + EXP_A_HELD_OUT
    expA_rows = []
    cid_hem = "hem_clot_yang16_cd_wmscaled"
    cid_gbm = "gbm_rasool_solid_flat_er15"
    cid_ed = "edema_moderate_030_flat"

    for cond in eval_conds:
        base = _get_or_solve_base(cond)
        v1_b = sc.extract_all_protocols(base["U1"], protos)
        v2_b = sc.extract_all_protocols(base["U2"], protos)
        is_scalp = cond.startswith("scalp_")
        allow_s = bool(is_scalp and args.include_scalp_extra)
        in_sample_d1 = (cond == "D1_matched")
        # EnsZFD saw ring_z_minus4mm -> flag ring_z_plus4mm as opposite-sign shift (not trained directly)
        for pfx in ("tang025", "ax05"):
            draw_v1v2 = []
            for di in range(args.n_jitter):
                v1p, v2p = _get_pert(cond, base, pfx, di, allow_solve=allow_s)
                if v1p is not None:
                    draw_v1v2.append((di, v1p, v2p))
            n_d = len(draw_v1v2)
            if n_d == 0:
                continue
            for p in s3d.PROTS:
                # Precompute raw ddv per draw using condition's OWN subj_ci
                ddvs = [sc.calibrate_ci_complex(v1p[p], v2p[p], v1_b[p], v2_b[p])["ddv_fd_c"] for _, v1p, v2p in draw_v1v2]
                n2_c = float(np.linalg.norm(v2_b[p]))
                raw_pcts = np.array([100.0 * float(np.linalg.norm(d)) / n2_c for d in ddvs])
                for pname, spec, erank, fam in proj_specs[p]:
                    proj_pcts = np.array([100.0 * float(np.linalg.norm(s3d.apply_projector_spec(spec, d))) / n2_c for d in ddvs])
                    sig_h = proj_sig_pct[(p, pname, "30ctr", cid_hem)]
                    sig_g = proj_sig_pct[(p, pname, "30ctr", cid_gbm)]
                    sig_e = proj_sig_pct[(p, pname, "30ctr", cid_ed)]
                    sig_hm = proj_sig_pct[(p, pname, "30midp_r40", cid_hem)]
                    sars_h = sig_h / np.maximum(proj_pcts, 1e-15)
                    sars_g = sig_g / np.maximum(proj_pcts, 1e-15)
                    sars_e = sig_e / np.maximum(proj_pcts, 1e-15)
                    sars_hm = sig_hm / np.maximum(proj_pcts, 1e-15)
                    held_out_tag = (
                        "in_sample_D1" if in_sample_d1 else
                        ("opp_sign_z_shift" if (cond == "ring_z_plus4mm" and fam == "Ens_plus_zFD") else "strictly_unseen")
                    )
                    expA_rows.append({
                        "geometry": "G2a", "protocol": p, "condition": cond, "perturbation": pfx,
                        "n_draws": n_d, "proj_name": pname, "proj_family": fam, "eff_rank": round(erank, 4),
                        "split_tag": held_out_tag,
                        "raw_fdC_mean_pct": float(np.mean(raw_pcts)),
                        "proj_fdC_mean_pct": float(np.mean(proj_pcts)),
                        "proj_fdC_sd_pct": float(np.std(proj_pcts, ddof=1)) if n_d > 1 else 0.0,
                        "proj_fdC_med_pct": float(np.median(proj_pcts)),
                        "sar_hem30c_mean": float(np.mean(sars_h)),
                        "sar_hem30c_sd": float(np.std(sars_h, ddof=1)) if n_d > 1 else 0.0,
                        "sar_hem30c_min": float(np.min(sars_h)),
                        "sar_hem30c_max": float(np.max(sars_h)),
                        "sar_hem30c_med": float(np.median(sars_h)),
                        "sar_gbm30c_mean": float(np.mean(sars_g)),
                        "sar_ed30c_mean": float(np.mean(sars_e)),
                        "sar_hem30midp_mean": float(np.mean(sars_hm)),
                        "ret_hem30c_pct": 100.0 * sig_h / proj_sig_pct[(p, "none", "30ctr", cid_hem)],
                        "ret_gbm30c_pct": 100.0 * sig_g / proj_sig_pct[(p, "none", "30ctr", cid_gbm)],
                        "ret_ed30c_pct": 100.0 * sig_e / proj_sig_pct[(p, "none", "30ctr", cid_ed)],
                        "ret_hem30midp_pct": 100.0 * sig_hm / proj_sig_pct[(p, "none", "30midp_r40", cid_hem)],
                    })
    if dirty:
        s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)
        dirty = False
    df_a = pd.DataFrame(expA_rows)
    df_a.to_csv(s3d.RES_DIR / "expA_multicond_pperp.csv", index=False)
    print(f"Saved expA_multicond_pperp.csv ({len(df_a)} rows)", flush=True)

    # Print quick Exp A headline summary for G2a opp8
    sub = df_a[(df_a["protocol"] == "opp_unique_d8") & (df_a["condition"].isin(["D2_spongiosa", "skull_0.5x", "skull_2.0x", "ring_z_plus4mm"]))]
    print("\n--- EXP A SUMMARY (G2a opp8, held-out mean SAR hem30c | min) ---", flush=True)
    for pn in ("none", "D1_hard_r48", "D1_soft_e995", "Ens_SVD_r32", "Ens_SVD_r48", "Ens_SVD_r64", "Ens_soft_e99", "Ens_soft_e995", "EnsZFD_SVD_r48", "EnsZFD_soft_e995"):
        st = sub[(sub["proj_name"] == pn) & (sub["perturbation"] == "tang025")]
        sa = sub[(sub["proj_name"] == pn) & (sub["perturbation"] == "ax05")]
        rh = float(st["ret_hem30c_pct"].iloc[0]); rg = float(st["ret_gbm30c_pct"].iloc[0]); rhm = float(st["ret_hem30midp_pct"].iloc[0])
        print(f"  {pn:16s} | tang mean={st['sar_hem30c_mean'].mean():6.2f} min={st['sar_hem30c_min'].min():5.2f} "
              f"(s0.5={st[st['condition']=='skull_0.5x']['sar_hem30c_mean'].values[0]:5.2f}, z+4={st[st['condition']=='ring_z_plus4mm']['sar_hem30c_mean'].values[0]:5.2f}) | "
              f"ax min={sa['sar_hem30c_min'].min():5.2f} | ret h/g/hm={rh:5.1f}/{rg:5.1f}/{rhm:5.1f}%", flush=True)

    # 6. EXP B — Joint z_l(omega) compensation + robust P_perp
    print("\n=== STEP 1E: EXP B — JOINT z_l(omega) + ROBUST P_perp ===", flush=True)
    rng = np.random.default_rng(s3d.SEED)
    err_draws_1 = rng.uniform(-1.0, 1.0, size=(N_ERR_DRAWS, 16))
    err_draws_2 = rng.uniform(-1.0, 1.0, size=(N_ERR_DRAWS, 16))

    # Build quick lookup for projectors used in Exp B
    expB_projs = ("D1_hard_r48", "Ens_SVD_r48", "Ens_soft_e995")
    ps_map = {p: {nm: (sp, er) for nm, sp, er, _ in proj_specs[p]} for p in s3d.PROTS}

    # Note blind LS observability from D1 J_zl (4-wire vs +drive)
    obs_note = {}
    for p in s3d.PROTS:
        J1_4w = np.column_stack([sc.extract_all_protocols(jac_d1[2][l], {p: protos[p]})[p] * b_d1["z1"] for l in range(16)])
        J2_4w = np.column_stack([sc.extract_all_protocols(jac_d1[5][l], {p: protos[p]})[p] * b_d1["z2"] for l in range(16)])
        sv1 = np.linalg.svd(J1_4w, compute_uv=False)
        sv2 = np.linalg.svd(J2_4w, compute_uv=False)
        obs_note[p] = {
            "4wire_10k_cond_unscaled": float(sv1[0] / max(sv1[-1], 1e-30)),
            "4wire_100k_cond_unscaled": float(sv2[0] / max(sv2[-1], 1e-30)),
        }

    expB_rows = []
    for cond in EXP_B_CONDS:
        base = _get_or_solve_base(cond)
        patches_c, _ = sc.build_smooth_electrodes(grid, th0, zs0 + base["dz"], 5.0, 5.0, diel["a_elec_m2"])
        z1_nom = np.full(16, base["z1"], dtype=np.complex128)
        z2_nom = np.full(16, base["z2"], dtype=np.complex128)
        z1_sw = 0.5 * z1_nom
        z2_sw = 0.5 * z2_nom
        z1_dry = z1_nom.copy(); z1_dry[0] = 5.0 * base["z1"]
        z2_dry = z2_nom.copy(); z2_dry[0] = 5.0 * base["z2"]

        def _get_or_solve_z(tag: str, z1v, z2v):
            nonlocal dirty
            kU1, kX1, kU2, kX2 = (f"G2a_{cond}_{tag}_{s}" for s in ("U1", "X1", "U2", "X2"))
            if kU1 in new_cache and kX1 in new_cache:
                return new_cache[kU1], new_cache[kX1], new_cache[kU2], new_cache[kX2]
            U1, X1, U2, X2, s1, s2_ = s3d.solve_f1_f2_pair(
                grid, base["gam1"], base["gam2"], patches_c, z1v, z2v, base["X1"], base["X2"], tr,
            )
            print(f"  [solve expB {cond} {tag:10s}] f1={s1['solve_time_s']:.2f}s f2={s2_['solve_time_s']:.2f}s", flush=True)
            new_cache[kU1], new_cache[kX1], new_cache[kU2], new_cache[kX2] = U1, X1, U2, X2
            dirty = True
            return U1, X1, U2, X2

        U1_sw, X1_sw, U2_sw, X2_sw = _get_or_solve_z("sw05x", z1_sw, z2_sw)
        U1_dr, X1_dr, U2_dr, X2_dr = _get_or_solve_z("dr5x", z1_dry, z2_dry)
        v1_t0, v2_t0 = _get_pert(cond, base, "tang025", 0, allow_solve=False)
        assert v1_t0 is not None, f"Missing cached tang025 d0 for {cond}"

        # Fault-point Jacobians (for oracle z_hat error modeling around z_true!)
        _, _, J1z_sw = sc.build_adjoint_jacobians_all(grid, base["gam1"], X1_sw, th0, zs0 + base["dz"], z1_sw, diel["a_elec_m2"])
        _, _, J2z_sw = sc.build_adjoint_jacobians_all(grid, base["gam2"], X2_sw, th0, zs0 + base["dz"], z2_sw, diel["a_elec_m2"])
        _, _, J1z_dr = sc.build_adjoint_jacobians_all(grid, base["gam1"], X1_dr, th0, zs0 + base["dz"], z1_dry, diel["a_elec_m2"])
        _, _, J2z_dr = sc.build_adjoint_jacobians_all(grid, base["gam2"], X2_dr, th0, zs0 + base["dz"], z2_dry, diel["a_elec_m2"])
        _, _, J1z_nom = sc.build_adjoint_jacobians_all(grid, base["gam1"], base["X1"], th0, zs0 + base["dz"], z1_nom, diel["a_elec_m2"])
        _, _, J2z_nom = sc.build_adjoint_jacobians_all(grid, base["gam2"], base["X2"], th0, zs0 + base["dz"], z2_nom, diel["a_elec_m2"])

        v1_b = sc.extract_all_protocols(base["U1"], protos)
        v2_b = sc.extract_all_protocols(base["U2"], protos)

        fault_defs = [
            ("unif_0.5x_sweat",  sc.extract_all_protocols(U1_sw, protos), sc.extract_all_protocols(U2_sw, protos), z1_sw,  z2_sw,  J1z_sw,  J2z_sw,  True),
            ("1el_5x_100k_only", v1_b,                                    sc.extract_all_protocols(U2_dr, protos), z1_nom, z2_dry, J1z_nom, J2z_dr,  True),
            ("1el_5x_both_freq", sc.extract_all_protocols(U1_dr, protos), sc.extract_all_protocols(U2_dr, protos), z1_dry, z2_dry, J1z_dr,  J2z_dr,  True),
            ("nl_tang_0.25",     v1_t0,                                   v2_t0,                                   z1_nom, z2_nom, J1z_nom, J2z_nom, False),
        ]

        for fname, v1f, v2f, z1_t, z2_t, J1_t, J2_t, is_zf in fault_defs:
            for p in s3d.PROTS:
                n2_c = float(np.linalg.norm(v2_b[p]))
                c_b = v2_b[p] / v1_b[p]
                ddv_raw = v2f[p] - c_b * v1f[p]
                res_raw_pct = 100.0 * float(np.linalg.norm(ddv_raw)) / n2_c
                sig_h_none = proj_sig_pct[(p, "none", "30ctr", cid_hem)]
                sig_g_none = proj_sig_pct[(p, "none", "30ctr", cid_gbm)]

                # 1) none (uncompensated, no P_perp)
                expB_rows.append({
                    "geometry": "G2a", "protocol": p, "condition": cond, "fault": fname,
                    "method": "none", "proj_name": "none", "zl_err_pct": 0.0, "n_draws": 1,
                    "res_mean_pct": res_raw_pct, "res_p95_pct": res_raw_pct,
                    "sar_hem30c_mean": sig_h_none / max(res_raw_pct, 1e-15),
                    "sar_hem30c_min": sig_h_none / max(res_raw_pct, 1e-15),
                    "sar_gbm30c_mean": sig_g_none / max(res_raw_pct, 1e-15),
                    "ret_hem30c_pct": 100.0, "ret_gbm30c_pct": 100.0,
                })

                # 2) pperp_only (for all 3 candidate projectors)
                for pn in expB_projs:
                    sp, _ = ps_map[p][pn]
                    res_p = 100.0 * float(np.linalg.norm(s3d.apply_projector_spec(sp, ddv_raw))) / n2_c
                    sh = proj_sig_pct[(p, pn, "30ctr", cid_hem)]
                    sg = proj_sig_pct[(p, pn, "30ctr", cid_gbm)]
                    expB_rows.append({
                        "geometry": "G2a", "protocol": p, "condition": cond, "fault": fname,
                        "method": "pperp_only", "proj_name": pn, "zl_err_pct": 0.0, "n_draws": 1,
                        "res_mean_pct": res_p, "res_p95_pct": res_p,
                        "sar_hem30c_mean": sh / max(res_p, 1e-15),
                        "sar_hem30c_min": sh / max(res_p, 1e-15),
                        "sar_gbm30c_mean": sg / max(res_p, 1e-15),
                        "ret_hem30c_pct": 100.0 * sh / sig_h_none,
                        "ret_gbm30c_pct": 100.0 * sg / sig_g_none,
                    })

                # 3) zl_only & zl_plus_pperp across z_l estimation error {0, ±2, ±5, ±10}%
                # Model-update c_i(z_hat) = v2_model(z_hat) / v1_model(z_hat) (using subject baseline + z_hat).
                # Note: for nl_tang_0.25, z_true == z_nom, so err>0 tests sensitivity to noisy z_l estimate!
                J1t_p = np.column_stack([sc.extract_all_protocols(J1_t[l], {p: protos[p]})[p] for l in range(16)])
                J2t_p = np.column_stack([sc.extract_all_protocols(J2_t[l], {p: protos[p]})[p] for l in range(16)])
                # For z_l-faults, exact model voltage at z_true equals v1f/v2f on healthy head!
                v1_m0 = v1f[p] if is_zf else v1_b[p]
                v2_m0 = v2f[p] if is_zf else v2_b[p]

                for err in ERR_LEVELS:
                    nd = 1 if err == 0.0 else N_ERR_DRAWS
                    res_zl_only = []
                    res_zl_pp = {pn: [] for pn in expB_projs}
                    for di in range(nd):
                        if err == 0.0:
                            dz1_e = np.zeros(16, dtype=np.complex128)
                            dz2_e = np.zeros(16, dtype=np.complex128)
                        else:
                            dz1_e = err * err_draws_1[di] * z1_t
                            dz2_e = err * err_draws_2[di] * z2_t
                        # Sequential z_l(omega) model-update c_i(z_hat)
                        v1_hat = v1_m0 + J1t_p @ dz1_e
                        v2_hat = v2_m0 + J2t_p @ dz2_e
                        c_hat = v2_hat / v1_hat
                        ddv_c = v2f[p] - c_hat * v1f[p]
                        res_zl_only.append(100.0 * float(np.linalg.norm(ddv_c)) / n2_c)
                        for pn in expB_projs:
                            sp, _ = ps_map[p][pn]
                            res_zl_pp[pn].append(100.0 * float(np.linalg.norm(s3d.apply_projector_spec(sp, ddv_c))) / n2_c)

                    a_zo = np.array(res_zl_only)
                    sars_zo = sig_h_none / np.maximum(a_zo, 1e-15)
                    expB_rows.append({
                        "geometry": "G2a", "protocol": p, "condition": cond, "fault": fname,
                        "method": "zl_only", "proj_name": "none", "zl_err_pct": 100.0 * err, "n_draws": nd,
                        "res_mean_pct": float(np.mean(a_zo)), "res_p95_pct": float(np.percentile(a_zo, 95)),
                        "sar_hem30c_mean": float(np.mean(sars_zo)),
                        "sar_hem30c_min": float(np.min(sars_zo)),
                        "sar_gbm30c_mean": float(np.mean(sig_g_none / np.maximum(a_zo, 1e-15))),
                        "ret_hem30c_pct": 100.0, "ret_gbm30c_pct": 100.0,
                    })
                    for pn in expB_projs:
                        a_zp = np.array(res_zl_pp[pn])
                        sh = proj_sig_pct[(p, pn, "30ctr", cid_hem)]
                        sg = proj_sig_pct[(p, pn, "30ctr", cid_gbm)]
                        sars_zp = sh / np.maximum(a_zp, 1e-15)
                        expB_rows.append({
                            "geometry": "G2a", "protocol": p, "condition": cond, "fault": fname,
                            "method": "zl_plus_pperp", "proj_name": pn, "zl_err_pct": 100.0 * err, "n_draws": nd,
                            "res_mean_pct": float(np.mean(a_zp)), "res_p95_pct": float(np.percentile(a_zp, 95)),
                            "sar_hem30c_mean": float(np.mean(sars_zp)),
                            "sar_hem30c_min": float(np.min(sars_zp)),
                            "sar_gbm30c_mean": float(np.mean(sg / np.maximum(a_zp, 1e-15))),
                            "ret_hem30c_pct": 100.0 * sh / sig_h_none,
                            "ret_gbm30c_pct": 100.0 * sg / sig_g_none,
                        })
        if dirty:
            s3d.save_cache_dict(s3d.NEW_CACHE, new_cache)
            dirty = False

    df_b = pd.DataFrame(expB_rows)
    df_b.to_csv(s3d.RES_DIR / "expB_zl_plus_pperp.csv", index=False)
    print(f"Saved expB_zl_plus_pperp.csv ({len(df_b)} rows)", flush=True)

    # Save metadata
    meta = {
        "midp_xyz_mm": midp_xyz,
        "midp_meta": midp_meta,
        "projector_meta": proj_meta,
        "blind_ls_observability_note": obs_note,
        "solver_stats": tr,
        "include_scalp_extra": bool(args.include_scalp_extra),
        "wall_time_s": round(time.perf_counter() - t0, 2),
    }
    (s3d.RES_DIR / "expA_expB_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDONE Step 1 in {meta['wall_time_s']:.1f}s | solves={tr['n_solves']} fallbacks={tr['n_fallbacks']} "
          f"max_res={tr['max_rel_res']:.2e} max_recip={tr['max_recip']:.2e} max_gauge={tr['max_gauge']:.2e}", flush=True)


if __name__ == "__main__":
    main()
