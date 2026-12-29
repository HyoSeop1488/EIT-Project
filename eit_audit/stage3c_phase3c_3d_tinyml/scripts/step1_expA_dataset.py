#!/usr/bin/env python3
"""Step 1 — Exp A: Larger MW-Born Dataset (4,000 train / 800 val) + Expanded Exact Nonlinear 3D FVM Test Sets.

Reuses cached 36 test_ID + 18 test_OOD exact nonlinear 3D FVM solves from `_cache_loc_stress_expB_tests.npz`
(strictly disjoint from the new train=4,000 / val=800 samples via coordinate exclusion guard!) and solves
fresh warm-started exact nonlinear 3D FVM (`src.fvm3d_cem`, complex-symmetric A=A^T, ssor_cocg rtol<=1e-10,
2x8 RHS batches) for the remaining test_ID (up to 64) and test_OOD (up to 36) lesions.

Saves compact arrays for Step 2 into gitignored download cache:
  eit_audit/stage1c_ext/downloads/3888381/_cache_phase3c_dataset.npz
And repo-tracked metadata/checks into:
  eit_audit/stage3c_phase3c_3d_tinyml/results/expA_test_lesions_meta.csv
  eit_audit/stage3c_phase3c_3d_tinyml/results/expA_parity_and_born_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_DIR = Path("/content/EIT-Project")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src import fvm3d_cem as fvm
from src import protocols as pr
from src import robust_pperp as rp
from src.features import calibrate_ci_complex

PRIOR_FDEIT3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_fdeit3d" / "scripts"
PRIOR_PATHSENS_SCRIPTS = REPO_DIR / "eit_audit" / "stage3b_explore_pathsens3d" / "scripts"
for _p in (str(PRIOR_FDEIT3D_SCRIPTS), str(PRIOR_PATHSENS_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fvm3d_complex import PRIOR_STEP2_JSON, load_dielectric_config, make_bg_gamma_active
from cases_loader import load_all_15_cases

DL_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_phase3c_3d_tinyml"
RES_DIR = OUT_DIR / "results"
LOG_DIR = OUT_DIR / "logs"

PRIOR_TEST_META_CSV = REPO_DIR / "eit_audit" / "stage3c_loc_stress" / "results" / "expB_test_lesions_meta.csv"
PRIOR_TEST_CACHE = DL_DIR / "_cache_loc_stress_expB_tests.npz"
NEW_NL_CACHE = DL_DIR / "_cache_phase3c_extra_nl.npz"
OUT_DATASET_NPZ = DL_DIR / "_cache_phase3c_dataset.npz"

PROTS = ("opp_unique_d8", "skip5_d6")
GEOM = "G2a"
PATH_LIST = ("hem_clot", "gbm", "edema")
OOD_CONDS = ("D2_spongiosa", "skull_0.5x", "ring_z_plus4mm")
SEED = 42


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=4000, help="Total train samples (25% null, 75% lesion)")
    ap.add_argument("--n-val", type=int, default=800, help="Total val samples (25% null, 75% lesion)")
    ap.add_argument("--n-test-id", type=int, default=64)
    ap.add_argument("--n-test-ood", type=int, default=36)
    ap.add_argument("--reuse-cached", action="store_true", default=True)
    return ap.parse_args()


def angle_to_sector8(deg: float) -> int:
    return int(((deg + 22.5) % 360.0) // 45.0)


def angle_to_quad4(sec8: int) -> int:
    return int(sec8 // 2)


def make_gammas(grid, diel, bg_dict):
    g1 = make_bg_gamma_active(grid.act_labels, bg_dict, 0, diel["f1_hz"], diel["eps0"])
    g2 = make_bg_gamma_active(grid.act_labels, bg_dict, 1, diel["f2_hz"], diel["eps0"])
    return g1, g2


def scale_bg_pair(pair, s):
    return ((pair[0][0] * s, pair[0][1] * s), (pair[1][0] * s, pair[1][1] * s))


def get_bg_and_zshift(diel, cond):
    bg_d1 = diel["bg_d1"]
    if cond == "D1_matched":
        return bg_d1, 0.0
    if cond == "D2_spongiosa":
        return diel["bg_d2"], 0.0
    if cond == "skull_0.5x":
        return {k: (scale_bg_pair(v, 0.5) if k in (2, 3) else v) for k, v in bg_d1.items()}, 0.0
    if cond == "skull_0.6x":
        return {k: (scale_bg_pair(v, 0.6) if k in (2, 3) else v) for k, v in bg_d1.items()}, 0.0
    if cond == "skull_1.7x":
        return {k: (scale_bg_pair(v, 1.7) if k in (2, 3) else v) for k, v in bg_d1.items()}, 0.0
    if cond == "ring_z_plus4mm":
        return bg_d1, 4.0
    raise ValueError(f"Unknown condition: {cond}")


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


def sample_pathology_params(rng: np.random.Generator, cls_name: str, lit_cases: Dict, lit_meta: Dict) -> Dict:
    """Sample realistic pathology brackets matching stage3c_loc_stress + honest labels."""
    wm = lit_meta["wm"]
    gm = lit_meta["gm"]
    wm_ratio = float(lit_meta["wm_sig_ratio_100k_10k"])

    if cls_name == "hem_clot":
        base_id = str(rng.choice(["hem_clot_yang16_cd_abs", "hem_clot_yang16_4ab_abs", "hem_clot_yang16_cd_wmscaled"]))
        bc = lit_cases[base_id]
        s_mult = float(rng.uniform(0.80, 1.20))
        s1 = float(bc.sigma_f1 * s_mult)
        s2 = float(bc.sigma_f2 * s_mult)
        er1 = float(rng.uniform(3300.0, 4400.0))
        er2 = float(rng.uniform(3100.0, min(3900.0, er1)))
        tag = f"{base_id}|±20%|APPROX_DIGITIZED/CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET"
        return {"pathology": "hem_clot", "sub_bracket": base_id, "sigma_f1": s1, "sigma_f2": s2, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": tag}

    if cls_name == "gbm":
        while True:
            s1 = float(rng.normal(0.353, 0.133))
            if 0.20 <= s1 <= 0.55:
                break
        slope_mode = str(rng.choice(["flat", "wm_matched"]))
        s2 = s1 if slope_mode == "flat" else float(s1 * wm_ratio)
        er_mult = float(rng.uniform(1.45, 2.18))
        er1 = float(er_mult * float(gm[0][1]))
        er2 = float(er_mult * float(gm[1][1]))
        return {"pathology": "gbm", "sub_bracket": f"rasool_{slope_mode}", "sigma_f1": s1, "sigma_f2": s2, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": "NEEDS_MANUAL_CITATION_CHECK|Rasool2023"}

    if cls_name == "edema":
        s_val = float(rng.uniform(0.118, 0.50))
        er1 = float(wm[0][1])
        er2 = float(wm[1][1])
        return {"pathology": "edema", "sub_bracket": "mixing_0.118_0.50", "sigma_f1": s_val, "sigma_f2": s_val, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": "PARAMETRIC_MIXING_BRACKET"}

    raise ValueError(cls_name)


def sphere_stats(grid, bm, center_xyz, diam_mm):
    b_idx = bm.sphere_brain_indices(center_xyz, diam_mm)
    c = np.asarray(center_xyz, dtype=np.float64)
    r = 0.5 * float(diam_mm)
    nx, ny, nz = grid.vol.shape
    x0 = max(0, int(np.floor((c[0] - r - grid.xs[0]) / grid.spacing_mm)))
    x1 = min(nx, int(np.ceil((c[0] + r - grid.xs[0]) / grid.spacing_mm)) + 1)
    y0 = max(0, int(np.floor((c[1] - r - grid.ys[0]) / grid.spacing_mm)))
    y1 = min(ny, int(np.ceil((c[1] + r - grid.ys[0]) / grid.spacing_mm)) + 1)
    z0 = max(0, int(np.floor((c[2] - r - grid.zs[0]) / grid.spacing_mm)))
    z1 = min(nz, int(np.ceil((c[2] + r - grid.zs[0]) / grid.spacing_mm)) + 1)
    gx, gy, gz = np.meshgrid(grid.xs[x0:x1], grid.ys[y0:y1], grid.zs[z0:z1], indexing="ij")
    gd2 = (gx - c[0]) ** 2 + (gy - c[1]) ** 2 + (gz - c[2]) ** 2
    lbls = grid.vol[x0:x1, y0:y1, z0:z1][gd2 <= r * r]
    n_geom = max(int(lbls.size), 1)
    n_gm = int(np.sum(lbls == 5))
    n_wm = int(np.sum(lbls == 6))
    n_csf = int(np.sum(lbls == 4))
    n_skull = int(np.sum((lbls == 2) | (lbls == 3)))
    n_scalp = int(np.sum(lbls == 1))
    n_air = int(np.sum(lbls == 0))
    n_b = int(b_idx.size)
    return b_idx, {
        "n_geom": int(lbls.size),
        "n_brain": n_b,
        "wm_frac_brain": float(n_wm / max(n_b, 1)),
        "gm_frac_brain": float(n_gm / max(n_b, 1)),
        "csf_frac_geom": float(n_csf / n_geom),
        "skull_frac_geom": float(n_skull / n_geom),
        "scalp_air_frac_geom": float((n_scalp + n_air) / n_geom),
    }


def sample_valid_sphere(
    rng: np.random.Generator,
    grid,
    bm,
    center_xy: np.ndarray,
    tier: str,
    target_sector: int | None = None,
    avoid_xyz: np.ndarray | None = None,
    min_dist_mm: float = 2.0,
    min_brain_vox: int = 4,
    r_min_deep: float = 0.0,
) -> Dict:
    d2_min = min_dist_mm ** 2
    for _ in range(1000):
        if tier == "deep_small":
            d_mm = float(rng.choice([20.0, 25.0]))
            r_mm = float(rng.uniform(r_min_deep, 25.0))
        elif tier == "mid_periph":
            d_mm = float(rng.choice([25.0, 30.0]))
            r_mm = float(rng.uniform(30.0, 50.0))
        elif tier == "any":
            d_mm = float(rng.choice([20.0, 25.0, 30.0]))
            r_mm = float(rng.uniform(0.0, 50.0))
        else:
            raise ValueError(tier)

        if target_sector is not None:
            th_deg = float((target_sector * 45.0 + rng.uniform(-22.0, 22.0)) % 360.0)
        else:
            th_deg = float(rng.uniform(0.0, 360.0))
        z_mm = float(rng.uniform(44.0, 68.0))
        cx = float(center_xy[0] + r_mm * np.cos(np.deg2rad(th_deg)))
        cy = float(center_xy[1] + r_mm * np.sin(np.deg2rad(th_deg)))

        if avoid_xyz is not None and len(avoid_xyz) > 0:
            diff = avoid_xyz - np.array([cx, cy, z_mm])[None, :]
            if float(np.min(np.sum(diff * diff, axis=1))) < d2_min:
                continue

        b_idx, st = sphere_stats(grid, bm, [cx, cy, z_mm], d_mm)
        if st["skull_frac_geom"] > 0.0 or st["scalp_air_frac_geom"] > 0.0 or st["n_brain"] < min_brain_vox:
            continue
        sec8 = angle_to_sector8(th_deg)
        return {
            "cx_mm": cx, "cy_mm": cy, "cz_mm": z_mm,
            "r_mm": r_mm, "theta_deg": th_deg, "diam_mm": d_mm,
            "sector8": sec8, "quad4": angle_to_quad4(sec8),
            "tier": "deep_small" if r_mm <= 25.0 else "mid_periph",
            "b_idx": b_idx,
            **st,
        }
    raise RuntimeError(f"Failed to sample valid sphere tier={tier}, sector={target_sector}")


def synth_null_residuals(rng: np.random.Generator, n_null: int, Fd: np.ndarray, Fl: np.ndarray, Fh: np.ndarray, proj_ens, n_ch: int) -> np.ndarray:
    """Generate realistic healthy post-P_perp residual draws strictly from D1/skull_0.6x/skull_1.7x ensemble (ZERO test peeking!).

    Mixes:
      - 40% small jitter residual (linear mismatch delta between D1 & skull_0.6/1.7x scaled to realistic post-Pperp amplitude)
      - 40% mild Ens_SVD-basis nuisance leakage scaled by U[0, 1] x ~0.004% (reflecting finite 2nd-order jitter residual post-Pperp)
      - 20% near-zero baseline (pure post-Pperp thermal noise will be added during evaluation/training)
    """
    M = n_ch
    d_low = Fl - Fd
    d_high = Fh - Fd
    out = np.zeros((n_null, M), dtype=np.complex128)
    for i in range(n_null):
        mode = i % 5
        if mode in (0, 1):
            # Random healthy nuisance vector u ~ N(0, I_48) on skull bracket delta
            u = rng.normal(0.0, 1.0, size=Fd.shape[1])
            w_mix = float(rng.uniform(-1.0, 1.0))
            base_d = d_high if w_mix >= 0 else d_low
            raw = abs(w_mix) * (base_d @ u) * float(rng.uniform(0.3, 1.2))
            p_real = proj_ens.apply(raw)
            out[i] = rp.from_real(p_real)
        elif mode in (2, 3):
            # Residual leakage along ensemble directions scaled to typical D1 post-P_perp nonlinear residual (~0.0002..0.0015%)
            u = rng.normal(0.0, 1.0, size=Fd.shape[1])
            raw = (Fd @ u)
            raw_n = raw / max(float(np.linalg.norm(raw)), 1e-30)
            amp = float(10.0 ** rng.uniform(-5.5, -4.3))  # ~3e-4% to 5e-3%
            # Keep mostly in orthogonal residual space via slight skull-bracket perturbation
            vec = proj_ens.apply(raw_n * amp + (d_low @ rng.normal(0.0, 1.0, size=Fd.shape[1])) * amp * 5.0)
            out[i] = rp.from_real(vec)
        else:
            out[i] = 0.0 + 0.0j
    return out


def main():
    args = parse_args()
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    n_tr_null = args.n_train // 4
    n_tr_les = args.n_train - n_tr_null
    n_va_null = args.n_val // 4
    n_va_les = args.n_val - n_va_null
    print(
        f"=== STEP 1 (EXP A): train={n_tr_null} null + {n_tr_les} les ({args.n_train}), "
        f"val={n_va_null} null + {n_va_les} les ({args.n_val}), "
        f"test_ID={args.n_test_id}, test_OOD={args.n_test_ood} ===",
        flush=True,
    )

    d4 = np.load(DL_DIR / "_cache_vox4mm.npz")
    s2 = json.loads(PRIOR_STEP2_JSON.read_text())
    diel = load_dielectric_config()
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)
    grid = fvm.build_fvm_grid(d4["vol"], d4["xs"], d4["ys"], d4["zs"], int(d4["iz_belt"]), center_xy)
    th0, zs0, _ = fvm.make_g2a_coords()
    protos = fvm.build_protocols(PROTS)
    all_cases, lit_meta = load_all_15_cases()
    lit_cases = {c.case_id: c for c in all_cases}

    base_store = dict(np.load(DL_DIR / "_cache_stage3c_baselines.npz"))
    rob_store = dict(np.load(DL_DIR / "_cache_stage3d_robust.npz"))
    pert_p = dict(np.load(DL_DIR / "_cache_stage3c_expA_perts.npz"))
    pert_e = dict(np.load(DL_DIR / "_cache_loc_stress_expA_extra.npz"))

    def _load_base(cond):
        bg, dz = get_bg_and_zshift(diel, cond)
        g1, g2 = make_gammas(grid, diel, bg)
        st = rob_store if f"{GEOM}_{cond}_U1" in rob_store else base_store
        return {
            "U1": st[f"{GEOM}_{cond}_U1"], "X1": st[f"{GEOM}_{cond}_X1"],
            "U2": st[f"{GEOM}_{cond}_U2"], "X2": st[f"{GEOM}_{cond}_X2"],
            "gam1": g1, "gam2": g2, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
            "dz": dz, "cond": cond,
        }

    b_d1 = _load_base("D1_matched")
    b_sk06 = _load_base("skull_0.6x")
    b_sk17 = _load_base("skull_1.7x")
    cond_bgs = {c: _load_base(c) for c in ("D1_matched",) + OOD_CONDS}

    # Build promoted projectors (default "ens_r32", ablation "ens_r48", reference "d1_hard_r48")
    F_d1, F_sk06, F_sk17 = {}, {}, {}
    proj_ens32, proj_ens48, proj_d1_48 = {}, {}, {}
    for p in PROTS:
        F_d1[p] = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_d1, p)
        F_sk06[p] = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_sk06, p)
        F_sk17[p] = build_nuisance_from_src(grid, diel, protos, th0, zs0, b_sk17, p)
        proj_ens32[p] = rp.build_robust_pperp(F_d1[p], preset=rp.DEFAULT_PRESET, F_skull_low=F_sk06[p], F_skull_high=F_sk17[p])
        proj_ens48[p] = rp.build_robust_pperp(F_d1[p], preset="ens_r48", F_skull_low=F_sk06[p], F_skull_high=F_sk17[p])
        proj_d1_48[p] = rp.build_robust_pperp(F_d1[p], preset="d1_hard_r48")

    # Build BrainAdjointModel from src.fvm3d_cem
    t_bm = time.perf_counter()
    bm = fvm.BrainAdjointModel(grid, b_d1["gam1"], b_d1["gam2"], b_d1["X1"], b_d1["X2"], protos, PROTS)
    print(f"Built BrainAdjointModel (n_brain={bm.n_brain:,}, n_faces={bm.n_faces:,}) in {time.perf_counter()-t_bm:.2f}s", flush=True)

    # 1. Load cached test_ID (36) + test_OOD (18) first so new train/val avoid ALL test coordinates!
    test_id_meta: List[Dict] = []
    test_ood_meta: List[Dict] = []
    prior_test_store = dict(np.load(PRIOR_TEST_CACHE)) if (args.reuse_cached and PRIOR_TEST_CACHE.exists()) else {}
    extra_nl_store = dict(np.load(NEW_NL_CACHE)) if NEW_NL_CACHE.exists() else {}

    if args.reuse_cached and PRIOR_TEST_META_CSV.exists() and prior_test_store:
        df_old = pd.read_csv(PRIOR_TEST_META_CSV)
        for _, row in df_old.iterrows():
            rec = row.to_dict()
            rec["cached_source"] = "loc_stress"
            if rec["split"] == "test_ID" and len(test_id_meta) < args.n_test_id:
                test_id_meta.append(rec)
            elif rec["split"] == "test_OOD" and len(test_ood_meta) < args.n_test_ood:
                test_ood_meta.append(rec)
        print(f"Reusing cached exact NL tests: test_ID={len(test_id_meta)}, test_OOD={len(test_ood_meta)}", flush=True)

    # Sample any additional test_ID / test_OOD lesions strictly disjoint from cached ones
    rng_test = np.random.default_rng(SEED + 5050)
    used_test_xyz = [(m["cx_mm"], m["cy_mm"], m["cz_mm"]) for m in (test_id_meta + test_ood_meta)]

    while len(test_id_meta) < args.n_test_id:
        i = len(test_id_meta)
        cls_name = PATH_LIST[i % 3]
        tier = "deep_small" if (i // 3) % 2 == 0 else "mid_periph"
        sec = ((i // 6) * 3 + (i % 3) + (1 if tier == "mid_periph" else 0)) % 8
        sp_info = sample_valid_sphere(
            rng_test, grid, bm, center_xy, tier, sec,
            avoid_xyz=np.array(used_test_xyz) if used_test_xyz else None,
            min_dist_mm=4.0, r_min_deep=8.0,
        )
        sp_info.pop("b_idx")
        pp = sample_pathology_params(rng_test, cls_name, lit_cases, lit_meta)
        rec = {**sp_info, **pp, "split": "test_ID", "condition": "D1_matched", "test_idx": i, "cached_source": "phase3c_fresh"}
        test_id_meta.append(rec)
        used_test_xyz.append((rec["cx_mm"], rec["cy_mm"], rec["cz_mm"]))

    # Ensure equal per-condition counts for test_OOD
    n_per_ood_target = args.n_test_ood // 3
    for ci, cond in enumerate(OOD_CONDS):
        cur_c = [m for m in test_ood_meta if m["condition"] == cond]
        while len(cur_c) < n_per_ood_target:
            j = len(cur_c)
            cls_name = PATH_LIST[j % 3]
            tier = "deep_small" if (j // 3) % 2 == 0 else "mid_periph"
            sec = (ci * 3 + j) % 8
            sp_info = sample_valid_sphere(
                rng_test, grid, bm, center_xy, tier, sec,
                avoid_xyz=np.array(used_test_xyz) if used_test_xyz else None,
                min_dist_mm=4.0, r_min_deep=8.0,
            )
            sp_info.pop("b_idx")
            pp = sample_pathology_params(rng_test, cls_name, lit_cases, lit_meta)
            rec = {**sp_info, **pp, "split": "test_OOD", "condition": cond, "test_idx": ci * n_per_ood_target + j, "cached_source": "phase3c_fresh"}
            test_ood_meta.append(rec)
            cur_c.append(rec)
            used_test_xyz.append((rec["cx_mm"], rec["cy_mm"], rec["cz_mm"]))

    # Re-index test_OOD cleanly preserving prior loc_stress lookup key
    for k_i, m in enumerate(test_ood_meta):
        if "orig_test_idx" not in m:
            m["orig_test_idx"] = int(m["test_idx"])
        m["test_idx"] = k_i
    for k_i, m in enumerate(test_id_meta):
        if "orig_test_idx" not in m:
            m["orig_test_idx"] = int(m["test_idx"])
        m["test_idx"] = k_i

    avoid_test_arr = np.array([(m["cx_mm"], m["cy_mm"], m["cz_mm"]) for m in (test_id_meta + test_ood_meta)], dtype=np.float64)

    # 2. Sample train (3,000 lesions) and val (600 lesions) strictly disjoint from ALL test coords (>= 2 mm)
    rng_tr = np.random.default_rng(SEED + 1111)
    rng_va = np.random.default_rng(SEED + 2222)

    def _sample_lesions(rng, n_tot, avoid_arr):
        lst = []
        for i in range(n_tot):
            cls_name = PATH_LIST[i % 3]
            # Mix tiers: balanced deep_small / mid_periph
            tier = "deep_small" if (i // 3) % 2 == 0 else "mid_periph"
            sp_info = sample_valid_sphere(rng, grid, bm, center_xy, tier, None, avoid_xyz=avoid_arr, min_dist_mm=2.0, r_min_deep=0.0)
            pp = sample_pathology_params(rng, cls_name, lit_cases, lit_meta)
            lst.append({**sp_info, **pp})
        return lst

    t_samp = time.perf_counter()
    tr_les = _sample_lesions(rng_tr, n_tr_les, avoid_test_arr)
    va_les = _sample_lesions(rng_va, n_va_les, avoid_test_arr)
    # Sanity check: min distance between train/val and any test sphere
    tr_xyz = np.array([(m["cx_mm"], m["cy_mm"], m["cz_mm"]) for m in tr_les])
    va_xyz = np.array([(m["cx_mm"], m["cy_mm"], m["cz_mm"]) for m in va_les])
    min_d_tr_te = float(np.sqrt(np.min(np.sum((tr_xyz[:, None, :] - avoid_test_arr[None, :, :]) ** 2, axis=2))))
    min_d_va_te = float(np.sqrt(np.min(np.sum((va_xyz[:, None, :] - avoid_test_arr[None, :, :]) ** 2, axis=2))))
    print(f"Sampled MW-Born lesion coords in {time.perf_counter()-t_samp:.2f}s (min_dist tr->test={min_d_tr_te:.2f} mm, va->test={min_d_va_te:.2f} mm)", flush=True)
    assert min_d_tr_te >= 2.0 and min_d_va_te >= 2.0

    # 3. Synthesize MW-Born complex ddv_fd_c (normalized by ||v2_ref||_2) for train & val + realistic post-P_perp nulls
    v1_d1 = fvm.extract_all_protocols(b_d1["U1"], protos)
    v2_d1 = fvm.extract_all_protocols(b_d1["U2"], protos)
    n2_d1 = {p: float(np.linalg.norm(v2_d1[p])) for p in PROTS}

    def _synth_lesions_mw_born(les_list):
        out = {p: np.zeros((len(les_list), len(v2_d1[p])), dtype=np.complex128) for p in PROTS}
        for i, m in enumerate(les_list):
            g1i = fvm.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
            g2i = fvm.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
            dv1, dv2 = bm.predict_mw_born(m["b_idx"], g1i, g2i)
            for p in PROTS:
                ddv = calibrate_ci_complex(v1_d1[p] + dv1[p], v2_d1[p] + dv2[p], v1_d1[p], v2_d1[p])["ddv_fd_c"]
                out[p][i] = ddv / n2_d1[p]
        return out

    t_mw = time.perf_counter()
    ddv_tr_les = _synth_lesions_mw_born(tr_les)
    ddv_va_les = _synth_lesions_mw_born(va_les)
    rng_null = np.random.default_rng(SEED + 3333)
    ddv_tr_null = {p: synth_null_residuals(rng_null, n_tr_null, F_d1[p], F_sk06[p], F_sk17[p], proj_ens32[p], len(v2_d1[p])) for p in PROTS}
    ddv_va_null = {p: synth_null_residuals(rng_null, n_va_null, F_d1[p], F_sk06[p], F_sk17[p], proj_ens32[p], len(v2_d1[p])) for p in PROTS}
    print(f"Synthesized MW-Born 4,000/800 + healthy residual nulls in {time.perf_counter()-t_mw:.2f}s", flush=True)

    # 4. Also evaluate MW-Born vs exact nonlinear 3D FVM on cached 30 mm ctr lesions (sanity check)
    ctr_store = dict(np.load(DL_DIR / "_cache_stage3c_center.npz"))
    b_idx_c30 = bm.sphere_brain_indices([22.65, -0.52, 56.0], 30.0)
    born_check = {}
    for cid in ("hem_clot_yang16_cd_wmscaled", "gbm_rasool_solid_flat_er15", "edema_moderate_030_flat"):
        cc = lit_cases[cid]
        g1i = fvm.admittivity(cc.sigma_f1, cc.eps_r_f1, diel["f1_hz"], diel["eps0"])
        g2i = fvm.admittivity(cc.sigma_f2, cc.eps_r_f2, diel["f2_hz"], diel["eps0"])
        dv1_mw, dv2_mw = bm.predict_mw_born(b_idx_c30, g1i, g2i)
        v1_nl = fvm.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U1"], protos)
        v2_nl = fvm.extract_all_protocols(ctr_store[f"G2a_D1_30ctr_{cid}_U2"], protos)
        born_check[cid] = {}
        for p in PROTS:
            ddv_nl = calibrate_ci_complex(v1_nl[p], v2_nl[p], v1_d1[p], v2_d1[p])["ddv_fd_c"]
            ddv_mw = calibrate_ci_complex(v1_d1[p] + dv1_mw[p], v2_d1[p] + dv2_mw[p], v1_d1[p], v2_d1[p])["ddv_fd_c"]
            pr_, rr_ = rp.to_real(ddv_mw), rp.to_real(ddv_nl)
            pp, rp_ = proj_ens32[p].apply(ddv_mw), proj_ens32[p].apply(ddv_nl)
            born_check[cid][p] = {
                "cos_raw": float(np.dot(pr_, rr_) / (np.linalg.norm(pr_) * np.linalg.norm(rr_))),
                "rel_raw": float(np.linalg.norm(pr_ - rr_) / np.linalg.norm(rr_)),
                "cos_ens_r32": float(np.dot(pp, rp_) / (np.linalg.norm(pp) * np.linalg.norm(rp_))),
                "rel_ens_r32": float(np.linalg.norm(pp - rp_) / np.linalg.norm(rp_)),
            }

    # 5. Solve EXACT nonlinear warm-started 3D FVM for any fresh test_ID / test_OOD lesions via src.fvm3d_cem!
    n_solves = 0
    n_fallbacks = 0
    max_rel_res = 0.0
    max_recip = 0.0
    max_gauge = 0.0
    t_nl0 = time.perf_counter()

    def _solve_test_split(meta_list):
        nonlocal n_solves, n_fallbacks, max_rel_res, max_recip, max_gauge
        out = {p: np.zeros((len(meta_list), len(v2_d1[p])), dtype=np.complex128) for p in PROTS}
        ref2 = {p: np.zeros_like(out[p]) for p in PROTS}
        for i, m in enumerate(meta_list):
            cond = m["condition"]
            cb = cond_bgs[cond]
            v1_r = fvm.extract_all_protocols(cb["U1"], protos)
            v2_r = fvm.extract_all_protocols(cb["U2"], protos)
            if m["cached_source"] == "loc_stress":
                kp = f"{GEOM}_{m['split']}_{m['orig_test_idx']}_{cond}"
                U1, U2 = prior_test_store[f"{kp}_U1"], prior_test_store[f"{kp}_U2"]
            else:
                kp = f"{GEOM}_{m['split']}_{m['test_idx']}_{cond}"
                k1, k2 = f"{kp}_U1", f"{kp}_U2"
                if k1 in extra_nl_store and k2 in extra_nl_store:
                    U1, U2 = extra_nl_store[k1], extra_nl_store[k2]
                else:
                    patches, _ = fvm.build_smooth_electrodes(grid, th0, zs0 + cb["dz"], a_elec_m2=diel["a_elec_m2"])
                    mk = fvm.make_sphere_mask_brain(grid, [m["cx_mm"], m["cy_mm"], m["cz_mm"]], m["diam_mm"])
                    g1 = cb["gam1"].copy()
                    g2 = cb["gam2"].copy()
                    g1[mk] = fvm.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
                    g2[mk] = fvm.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
                    A1 = fvm.assemble_fvm_cem_complex(grid, g1, patches, cb["z1"], check_sym=False)
                    U1, _, st1 = fvm.solve_all_electrodes_fvm3d(A1, grid.n_act, L=16, omega=1.55, x0_mat=cb["X1"], rtol=1e-10, batch_size=8, use_numba=True)
                    A2 = fvm.assemble_fvm_cem_complex(grid, g2, patches, cb["z2"], check_sym=False)
                    U2, _, st2 = fvm.solve_all_electrodes_fvm3d(A2, grid.n_act, L=16, omega=1.55, x0_mat=cb["X2"], rtol=1e-10, batch_size=8, use_numba=True)
                    n_solves += 2
                    if st1["used_fallback_tol"] or st2["used_fallback_tol"]:
                        n_fallbacks += 1
                    max_rel_res = max(max_rel_res, float(st1["max_rel_res"]), float(st2["max_rel_res"]))
                    max_recip = max(max_recip, float(st1["recip_err"]), float(st2["recip_err"]))
                    max_gauge = max(max_gauge, float(st1["gauge_err"]), float(st2["gauge_err"]))
                    extra_nl_store[k1], extra_nl_store[k2] = U1, U2
                    if n_solves % 12 == 0:
                        np.savez(NEW_NL_CACHE, **extra_nl_store)
                        print(f"  [{m['split']}] {i+1}/{len(meta_list)} (new_solves={n_solves}, {time.perf_counter()-t_nl0:.1f}s)", flush=True)
            v1_t = fvm.extract_all_protocols(U1, protos)
            v2_t = fvm.extract_all_protocols(U2, protos)
            for p in PROTS:
                n2r = float(np.linalg.norm(v2_r[p]))
                ddv = calibrate_ci_complex(v1_t[p], v2_t[p], v1_r[p], v2_r[p])["ddv_fd_c"]
                out[p][i] = ddv / n2r
                ref2[p][i] = v2_r[p] / n2r
        np.savez(NEW_NL_CACHE, **extra_nl_store)
        print(f"  [{meta_list[0]['split']}] ready N={len(meta_list)} (new_solves={n_solves}, {time.perf_counter()-t_nl0:.1f}s)", flush=True)
        return out, ref2

    ddv_id, ref2_id = _solve_test_split(test_id_meta)
    ddv_ood, ref2_ood = _solve_test_split(test_ood_meta)

    # 6. Collect exact nonlinear jitter-only null draws (D1: 10, OOD: 30 = 10 x 3 conds)
    def _load_pert_pair(cond, pfx, di):
        k1, k2 = f"{GEOM}_{cond}_{pfx}_d{di}_U1", f"{GEOM}_{cond}_{pfx}_d{di}_U2"
        for st in (pert_e, pert_p):
            if k1 in st and k2 in st:
                return st[k1], st[k2]
        raise KeyError(k1)

    null_id, null_id_ref2, null_id_cond = {}, {}, []
    null_ood, null_ood_ref2, null_ood_cond = {}, {}, []
    for p in PROTS:
        vecs_d1, r2_d1 = [], []
        for pfx in ("tang025", "ax05"):
            for di in range(5):
                U1p, U2p = _load_pert_pair("D1_matched", pfx, di)
                v1p = fvm.extract_all_protocols(U1p, {p: protos[p]})[p]
                v2p = fvm.extract_all_protocols(U2p, {p: protos[p]})[p]
                vecs_d1.append(calibrate_ci_complex(v1p, v2p, v1_d1[p], v2_d1[p])["ddv_fd_c"] / n2_d1[p])
                r2_d1.append(v2_d1[p] / n2_d1[p])
                if p == PROTS[0]:
                    null_id_cond.append(f"D1_matched_{pfx}_d{di}")
        null_id[p] = np.vstack(vecs_d1)
        null_id_ref2[p] = np.vstack(r2_d1)

        vecs_o, r2_o = [], []
        for cond in OOD_CONDS:
            cb = cond_bgs[cond]
            v1o = fvm.extract_all_protocols(cb["U1"], {p: protos[p]})[p]
            v2o = fvm.extract_all_protocols(cb["U2"], {p: protos[p]})[p]
            n2o = float(np.linalg.norm(v2o))
            for pfx in ("tang025", "ax05"):
                for di in range(5):
                    U1p, U2p = _load_pert_pair(cond, pfx, di)
                    v1p = fvm.extract_all_protocols(U1p, {p: protos[p]})[p]
                    v2p = fvm.extract_all_protocols(U2p, {p: protos[p]})[p]
                    vecs_o.append(calibrate_ci_complex(v1p, v2p, v1o, v2o)["ddv_fd_c"] / n2o)
                    r2_o.append(v2o / n2o)
                    if p == PROTS[0]:
                        null_ood_cond.append(f"{cond}_{pfx}_d{di}")
        null_ood[p] = np.vstack(vecs_o)
        null_ood_ref2[p] = np.vstack(r2_o)

    # 7. Also compute MW-Born vs EXACT NL check on ALL test_ID lesions (diagnostic!)
    mw_vs_nl_id = {}
    for p in PROTS:
        rels, coss = [], []
        for i, m in enumerate(test_id_meta):
            b_idx = bm.sphere_brain_indices([m["cx_mm"], m["cy_mm"], m["cz_mm"]], m["diam_mm"])
            g1i = fvm.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
            g2i = fvm.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
            dv1, dv2 = bm.predict_mw_born(b_idx, g1i, g2i)
            ddv_mw = calibrate_ci_complex(v1_d1[p] + dv1[p], v2_d1[p] + dv2[p], v1_d1[p], v2_d1[p])["ddv_fd_c"] / n2_d1[p]
            pp, rr = proj_ens32[p].apply(ddv_mw), proj_ens32[p].apply(ddv_id[p][i])
            coss.append(float(np.dot(pp, rr) / max(np.linalg.norm(pp) * np.linalg.norm(rr), 1e-30)))
            rels.append(float(np.linalg.norm(pp - rr) / max(np.linalg.norm(rr), 1e-30)))
        mw_vs_nl_id[p] = {
            "n": len(test_id_meta),
            "cos_ens_r32_med": float(np.median(coss)),
            "cos_ens_r32_min": float(np.min(coss)),
            "rel_ens_r32_med": float(np.median(rels)),
            "rel_ens_r32_p90": float(np.quantile(rels, 0.90)),
        }

    # 8. Save metadata CSV & compact dataset NPZ for Step 2
    meta_cols = [
        "split", "test_idx", "orig_test_idx", "cached_source", "condition",
        "pathology", "sub_bracket", "source_tag", "tier", "sector8", "quad4",
        "theta_deg", "r_mm", "cx_mm", "cy_mm", "cz_mm", "diam_mm",
        "n_brain", "n_geom", "wm_frac_brain", "gm_frac_brain", "csf_frac_geom",
        "skull_frac_geom", "scalp_air_frac_geom", "sigma_f1", "sigma_f2", "eps_r_f1", "eps_r_f2",
    ]
    pd.DataFrame([{k: m[k] for k in meta_cols} for m in (test_id_meta + test_ood_meta)]).to_csv(
        RES_DIR / "expA_test_lesions_meta.csv", index=False
    )

    p2i = {"hem_clot": 0, "gbm": 1, "edema": 2}
    p2b = {"hem_clot": 0, "gbm": 1, "edema": 1}

    save_dict = {
        "center_xy": center_xy,
        "brain_xyz": bm.brain_xyz,
        "tr_les_cx": np.array([m["cx_mm"] for m in tr_les]),
        "tr_les_cy": np.array([m["cy_mm"] for m in tr_les]),
        "tr_les_cz": np.array([m["cz_mm"] for m in tr_les]),
        "tr_les_r": np.array([m["r_mm"] for m in tr_les]),
        "tr_les_th_deg": np.array([m["theta_deg"] for m in tr_les]),
        "tr_les_sec8": np.array([m["sector8"] for m in tr_les], dtype=np.int32),
        "tr_les_quad4": np.array([m["quad4"] for m in tr_les], dtype=np.int32),
        "tr_les_tier": np.array([0 if m["tier"] == "deep_small" else 1 for m in tr_les], dtype=np.int32),
        "tr_les_path": np.array([p2i[m["pathology"]] for m in tr_les], dtype=np.int32),
        "tr_les_sub2": np.array([p2b[m["pathology"]] for m in tr_les], dtype=np.int32),
        "va_les_cx": np.array([m["cx_mm"] for m in va_les]),
        "va_les_cy": np.array([m["cy_mm"] for m in va_les]),
        "va_les_cz": np.array([m["cz_mm"] for m in va_les]),
        "va_les_r": np.array([m["r_mm"] for m in va_les]),
        "va_les_th_deg": np.array([m["theta_deg"] for m in va_les]),
        "va_les_sec8": np.array([m["sector8"] for m in va_les], dtype=np.int32),
        "va_les_quad4": np.array([m["quad4"] for m in va_les], dtype=np.int32),
        "va_les_tier": np.array([0 if m["tier"] == "deep_small" else 1 for m in va_les], dtype=np.int32),
        "va_les_path": np.array([p2i[m["pathology"]] for m in va_les], dtype=np.int32),
        "va_les_sub2": np.array([p2b[m["pathology"]] for m in va_les], dtype=np.int32),
        "null_id_cond": np.array(null_id_cond),
        "null_ood_cond": np.array(null_ood_cond),
        "id_cond": np.array([m["condition"] for m in test_id_meta]),
        "ood_cond": np.array([m["condition"] for m in test_ood_meta]),
    }
    for p in PROTS:
        save_dict[f"{p}_tr_les"] = ddv_tr_les[p]
        save_dict[f"{p}_va_les"] = ddv_va_les[p]
        save_dict[f"{p}_tr_null"] = ddv_tr_null[p]
        save_dict[f"{p}_va_null"] = ddv_va_null[p]
        save_dict[f"{p}_test_id"] = ddv_id[p]
        save_dict[f"{p}_test_id_ref2"] = ref2_id[p]
        save_dict[f"{p}_test_ood"] = ddv_ood[p]
        save_dict[f"{p}_test_ood_ref2"] = ref2_ood[p]
        save_dict[f"{p}_null_id"] = null_id[p]
        save_dict[f"{p}_null_id_ref2"] = null_id_ref2[p]
        save_dict[f"{p}_null_ood"] = null_ood[p]
        save_dict[f"{p}_null_ood_ref2"] = null_ood_ref2[p]
        save_dict[f"{p}_v1_d1"] = v1_d1[p]
        save_dict[f"{p}_v2_d1"] = v2_d1[p]
        save_dict[f"{p}_F_d1"] = F_d1[p]
        save_dict[f"{p}_F_sk06"] = F_sk06[p]
        save_dict[f"{p}_F_sk17"] = F_sk17[p]
        save_dict[f"{p}_ens32_U"] = proj_ens32[p].U
        save_dict[f"{p}_ens48_U"] = proj_ens48[p].U
        save_dict[f"{p}_d1_48_U"] = proj_d1_48[p].U
        # Save S_lin (real-stacked at uniform 1 S/m conductive perturbation -> classic 3D slice Jacobian!)
        # Build unit-conductivity fdC linear Jacobian strictly on D1 for Classical/TinyGN solvers!
        dv1_u = bm.S1_lin[p]  # dU1 / dgam1
        dv2_u = bm.S2_lin[p]  # dU2 / dgam2
        c_b = (v2_d1[p] / v1_d1[p])[:, None]
        # Normalized unit real-sigma sensitivity: d(ddv_fd_c / ||v2_d1||) / d(sigma_flat)
        J_fdC = (dv2_u - c_b * dv1_u) / n2_d1[p]  # (M, n_brain) complex128
        save_dict[f"{p}_J_fdC_cplx"] = J_fdC.astype(np.complex64)
        # Unit uniform conductive brain response (0 lesion peeking!)
        dv1_uni = bm.S1_lin[p] @ np.full(bm.n_brain, 0.01 + 0.0j, dtype=np.complex128)
        dv2_uni = bm.S2_lin[p] @ np.full(bm.n_brain, 0.01 + 0.0j, dtype=np.complex128)
        ddv_uni = calibrate_ci_complex(v1_d1[p] + dv1_uni, v2_d1[p] + dv2_uni, v1_d1[p], v2_d1[p])["ddv_fd_c"]
        u_pos = proj_ens32[p].apply(ddv_uni)
        save_dict[f"{p}_u_pos_ens32"] = u_pos / max(float(np.linalg.norm(u_pos)), 1e-30)
        u_pos48 = proj_ens48[p].apply(ddv_uni)
        save_dict[f"{p}_u_pos_ens48"] = u_pos48 / max(float(np.linalg.norm(u_pos48)), 1e-30)

    # Also save 1 injected e0 fault test (cached detached 1000x + 30mm ctr lesion? We also save healthy fault!)
    if "G2a_D1_fault_detached_1000x_U1" in rob_store:
        for p in PROTS:
            vf1 = fvm.extract_all_protocols(rob_store["G2a_D1_fault_detached_1000x_U1"], {p: protos[p]})[p]
            vf2 = fvm.extract_all_protocols(rob_store["G2a_D1_fault_detached_1000x_U2"], {p: protos[p]})[p]
            save_dict[f"{p}_fault_e0_healthy"] = calibrate_ci_complex(vf1, vf2, v1_d1[p], v2_d1[p])["ddv_fd_c"] / n2_d1[p]

    np.savez(OUT_DATASET_NPZ, **save_dict)

    # Save Exp A check JSON
    check_out = {
        "stage": "STAGE3C_PHASE3C_3D_TINYML_EXP_A",
        "counts": {
            "train_total": int(args.n_train),
            "train_null": int(n_tr_null),
            "train_lesion": int(n_tr_les),
            "val_total": int(args.n_val),
            "val_null": int(n_va_null),
            "val_lesion": int(n_va_les),
            "test_id_lesion": int(len(test_id_meta)),
            "test_id_null_nl": int(len(null_id_cond)),
            "test_ood_lesion": int(len(test_ood_meta)),
            "test_ood_null_nl": int(len(null_ood_cond)),
            "test_id_cached": int(sum(1 for m in test_id_meta if m["cached_source"] == "loc_stress")),
            "test_id_fresh": int(sum(1 for m in test_id_meta if m["cached_source"] == "phase3c_fresh")),
            "test_ood_cached": int(sum(1 for m in test_ood_meta if m["cached_source"] == "loc_stress")),
            "test_ood_fresh": int(sum(1 for m in test_ood_meta if m["cached_source"] == "phase3c_fresh")),
        },
        "disjointness_mm": {
            "min_dist_train_to_test": round(min_d_tr_te, 3),
            "min_dist_val_to_test": round(min_d_va_te, 3),
        },
        "solver_stats_fresh_nl": {
            "n_solves": int(n_solves),
            "n_fallbacks": int(n_fallbacks),
            "max_rel_res": max_rel_res,
            "max_recip_err": max_recip,
            "max_gauge_err": max_gauge,
        },
        "mw_born_vs_nl_30ctr": born_check,
        "mw_born_vs_nl_test_id": mw_vs_nl_id,
        "caveats": [
            "single 49 y male MRI (3888381)",
            "+Y/-Y chirality UNVERIFIED",
            "APPROX_DIGITIZED",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET",
            "PARAMETRIC_MIXING_BRACKET",
            "NEEDS_MANUAL_CITATION_CHECK",
            "single-anatomy parametric cross-subject proxies",
        ],
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (RES_DIR / "expA_parity_and_born_check.json").write_text(json.dumps(check_out, indent=2))
    print(f"=== EXP A DONE in {time.perf_counter()-t0:.1f}s (new_solves={n_solves}, fallbacks={n_fallbacks}) ===", flush=True)
    print(json.dumps(check_out["mw_born_vs_nl_test_id"], indent=2), flush=True)


if __name__ == "__main__":
    main()
