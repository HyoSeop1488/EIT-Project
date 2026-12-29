#!/usr/bin/env python3
"""Step 2 — Exp B (Non-Template Randomized Localization & Realism Audit) + Exp C (Correlated Drift & 1 deg Phase Quantization).

Exp B:
  - Fast D1 training/validation dictionary (N_train=800, N_val=200 + healthy/null) via
    MW-Born (Maxwell-Wagner effective-contrast Geselowitz adjoint sensitivity — verified
    against exact nonlinear 30 mm center solves: cos=+0.990..+0.998, rel=0.115..0.187).
  - Randomized realistic pathology brackets (hem_clot, gbm [Rasool 2023], edema [mixing bracket]).
  - Strict nonlinear warm-started 3D FVM held-out test sets (ZERO inverse crime!):
      * test_ID  (D1, N=36 or 48, randomized angles/radii/z/d/sigma, zero skull spill, zero template copies)
      * test_OOD (N=18 or 24, stratified equally across D2_spongiosa, skull_0.5x, ring_z_plus4mm,
                  using each head's own subj_ci + D1-nominal P_perp!)
      * Plus REAL nonlinear jitter-only healthy/null draws from Exp A!
  - Leak-free linear/kernel-free ML models fit strictly on D1 train, tuned strictly on val,
    evaluated across ALL FOUR splits (train, val, test_ID, test_OOD) at SNR 60..80 dB,
    equal-time 70 dB (opp8 K=2 vs skip5 K=1), and K=64* ideal white-noise lower bound.

Exp C (zero extra FVM solves!):
  - Equicorrelated inter-channel drift rho in {0.0, 0.5, 0.8} (raw vs simple common-mode/mean-removed)
    at SNR in {65, 70, 75} dB on test_ID and test_OOD.
  - 1 deg phase-quantization ablation matching the 45.95 dB rms(U[-0.5, 0.5] deg) ceiling.

Saves:
  - results/expB_test_lesions_meta.csv
  - results/expB_metrics_all_splits.csv
  - results/expB_confusion_matrices.json
  - results/expC_drift_and_quant_stress.csv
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import loc_stress_common as lsc  # noqa: E402

sc = lsc.sc

SNR_SWEEP_DB = (60.0, 65.0, 70.0, 75.0, 80.0)
N_MC_TEST = 40
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
LOGREG_CS = (0.01, 0.1, 1.0, 10.0, 100.0)

PATH_LIST = ("hem_clot", "gbm", "edema")
PATH_TO_IDX = {"hem_clot": 0, "gbm": 1, "edema": 2}
PATH_TO_BIN = {"hem_clot": 0, "gbm": 1, "edema": 1}  # 0=clot (resistive), 1=conductive (GBM/edema)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test-id", type=int, default=36, help="Multiple of 3 (default 36: 12 per pathology, 2 tiers, 8 sectors; use 48 for full)")
    ap.add_argument("--n-test-ood", type=int, default=18, help="Multiple of 9 (default 18: 6 per cond x 3 conds; use 24 for 8 per cond)")
    ap.add_argument("--n-mc-test", type=int, default=N_MC_TEST)
    ap.add_argument("--born-mode", type=str, default="mw_born", choices=("mw_born", "s_lin", "face_born"))
    return ap.parse_args()


def angle_to_sector8(deg: float) -> int:
    return int(((deg + 22.5) % 360.0) // 45.0)


def angle_to_quad4(sec8: int) -> int:
    return int(sec8 // 2)


def circ_sector_dist(pred, true, n_sec: int = 8):
    d = np.abs(pred - true)
    return np.minimum(d, n_sec - d)


def circ_angle_err_deg(pred_deg, true_deg):
    d = np.abs(((pred_deg - true_deg + 180.0) % 360.0) - 180.0)
    return d


def sample_pathology_params(rng: np.random.Generator, cls_name: str, diel: Dict, lit_cases: Dict, lit_meta: Dict) -> Dict:
    """Sample realistic pathology dielectric params strictly within verified/tagged brackets."""
    wm = lit_meta["wm"]
    gm = lit_meta["gm"]
    wm_ratio = float(lit_meta["wm_sig_ratio_100k_10k"])

    if cls_name == "hem_clot":
        base_id = rng.choice(["hem_clot_yang16_cd_abs", "hem_clot_yang16_4ab_abs", "hem_clot_yang16_cd_wmscaled"])
        bc = lit_cases[base_id]
        s_mult = float(rng.uniform(0.80, 1.20))
        s1 = bc.sigma_f1 * s_mult
        s2 = bc.sigma_f2 * s_mult
        er1 = float(rng.uniform(3300.0, 4400.0))
        er2 = float(rng.uniform(3100.0, min(3900.0, er1)))
        tag = f"{base_id}|±20%|APPROX_DIGITIZED/CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET"
        return {"pathology": "hem_clot", "sub_bracket": base_id, "sigma_f1": s1, "sigma_f2": s2, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": tag}

    if cls_name == "gbm":
        # Rasool 2023 Normal(0.353, 0.133^2) truncated to [0.20, 0.55] S/m
        while True:
            s1 = float(rng.normal(0.353, 0.133))
            if 0.20 <= s1 <= 0.55:
                break
        slope_mode = str(rng.choice(["flat", "wm_matched"]))
        s2 = s1 if slope_mode == "flat" else s1 * wm_ratio
        er_mult = float(rng.uniform(1.45, 2.18))
        er1 = er_mult * float(gm[0][1])
        er2 = er_mult * float(gm[1][1])
        return {"pathology": "gbm", "sub_bracket": f"rasool_{slope_mode}", "sigma_f1": s1, "sigma_f2": s2, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": "NEEDS_MANUAL_CITATION_CHECK|Rasool2023"}

    if cls_name == "edema":
        s_val = float(rng.uniform(0.118, 0.50))
        er1 = float(wm[0][1])
        er2 = float(wm[1][1])
        return {"pathology": "edema", "sub_bracket": "mixing_0.118_0.50", "sigma_f1": s_val, "sigma_f2": s_val, "eps_r_f1": er1, "eps_r_f2": er2, "source_tag": "PARAMETRIC_MIXING_BRACKET"}

    raise ValueError(cls_name)


def sample_valid_sphere(
    rng: np.random.Generator,
    bm: lsc.BrainAdjointModel,
    center_xy: np.ndarray,
    tier: str,
    target_sector: int | None = None,
    avoid_list: Sequence[Tuple[float, float, float]] = (),
    min_brain_vox: int = 4,
    r_min_deep: float = 0.0,
) -> Dict:
    """Rejection-sample a brain-only sphere (skull_frac==0, scalp_air_frac==0)."""
    for _ in range(500):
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

        # Avoid template overlap with prior list (2 mm distance guard)
        if avoid_list:
            too_close = False
            for ax, ay, az in avoid_list:
                if (cx - ax) ** 2 + (cy - ay) ** 2 + (z_mm - az) ** 2 < 4.0:
                    too_close = True
                    break
            if too_close:
                continue

        b_idx, st = bm.sphere_brain_indices([cx, cy, z_mm], d_mm)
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
    raise RuntimeError(f"Failed to sample valid sphere for tier={tier}, target_sector={target_sector}")


def mw_born_predict(bm: lsc.BrainAdjointModel, b_idx: np.ndarray, g1_inc: complex, g2_inc: complex):
    """Exact dipole-matched Maxwell-Wagner effective-contrast Born prediction."""
    gb1 = bm.gam1_brain[b_idx]
    gb2 = bm.gam2_brain[b_idx]
    dg1_mw = 3.0 * gb1 * (g1_inc - gb1) / (g1_inc + 2.0 * gb1)
    dg2_mw = 3.0 * gb2 * (g2_inc - gb2) / (g2_inc + 2.0 * gb2)
    dv1 = {p: bm.S1_lin[p][:, b_idx] @ dg1_mw for p in bm.prot_names}
    dv2 = {p: bm.S2_lin[p][:, b_idx] @ dg2_mw for p in bm.prot_names}
    return dv1, dv2


def build_unit_uniform_brain_response(bm: lsc.BrainAdjointModel, p: str, v1_ref: np.ndarray, v2_ref: np.ndarray, Q: np.ndarray, diel: Dict) -> np.ndarray:
    """Analytical D1 uniform conductive brain sensitivity vector (0 lesion peeking!) for sign-invariant phase/polarity feature."""
    # Small +0.01 S/m uniform brain shift -> linear complex response post-P_perp
    dv1 = bm.S1_lin[p] @ np.full(bm.n_brain, 0.01 + 0.0j, dtype=np.complex128)
    dv2 = bm.S2_lin[p] @ np.full(bm.n_brain, 0.01 + 0.0j, dtype=np.complex128)
    ddv = sc.calibrate_ci_complex(v1_ref + dv1, v2_ref + dv2, v1_ref, v2_ref)["ddv_fd_c"]
    u = sc.proj_perp_vec_real(Q, ddv)
    return u / max(float(np.linalg.norm(u)), 1e-30)


def extract_subtype_features(Y_real: np.ndarray, u_pos_real: np.ndarray) -> np.ndarray:
    """Compact rotation-invariant complex + polarity summary features from post-P_perp [Re; Im] vectors.

    Features (6-d, ZERO kernels, ZERO lesion peeking):
      0: log10(||y||_2 + 1e-12)
      1: ||Re||^2 / ||y||^2
      2: ||Im||^2 / ||y||^2
      3: 2 * Re^T Im / ||y||^2          (sin(2*phase) invariant to +/- flip)
      4: dot(y/||y||, u_pos)            (separates resistive clot vs conductive GBM/edema across 360 deg!)
      5: Re^T Im_u_pos cross-sign proxy (dot(rot90(y)/||y||, u_pos) -> captures phase tilt sign!)
    """
    half = Y_real.shape[1] // 2
    re = Y_real[:, :half]
    im = Y_real[:, half:]
    n2 = np.sum(Y_real ** 2, axis=1)
    nrm = np.sqrt(np.maximum(n2, 1e-30))
    rr = np.sum(re ** 2, axis=1) / np.maximum(n2, 1e-30)
    ii = np.sum(im ** 2, axis=1) / np.maximum(n2, 1e-30)
    ri = 2.0 * np.sum(re * im, axis=1) / np.maximum(n2, 1e-30)
    Yu = Y_real / nrm[:, None]
    dot_pos = Yu @ u_pos_real
    # 90-deg complex rotation of z = re + j im is (-im + j re)
    Yu_rot = np.hstack([-im, re]) / nrm[:, None]
    dot_rot = Yu_rot @ u_pos_real
    return np.column_stack([np.log10(nrm + 1e-12), rr, ii, ri, dot_pos, dot_rot])


def add_white_noise_proj(rng: np.random.Generator, Y_clean: np.ndarray, Q: np.ndarray, n_ch: int, snr_db: float) -> np.ndarray:
    """Add complex white Gaussian noise ||n||_2/||v2_ref||_2 = 10^(-SNR/20) in post-P_perp space (Y is normalized by ||v2_ref||_2!)."""
    sigma = (10.0 ** (-snr_db / 20.0)) / np.sqrt(2.0 * n_ch)
    noise = rng.normal(0.0, sigma, size=Y_clean.shape)
    if Q.shape[1] > 0:
        noise = noise - (noise @ Q) @ Q.T
    return Y_clean + noise


def add_correlated_noise_real(rng: np.random.Generator, Y_clean: np.ndarray, Q: np.ndarray, n_ch: int, snr_db: float, rho: float, remove_cm: bool) -> np.ndarray:
    """Add equicorrelated inter-channel noise to post-P_perp [Re; Im] vectors (Re and Im each equicorrelated with rho).

    Verify: Var(n_j) = sigma^2, Corr(n_i, n_j) = rho for i != j within Re and within Im.
    If remove_cm=True, subtract per-frame Re mean and per-frame Im mean before evaluation (simple common-mode removal).
    """
    sigma = (10.0 ** (-snr_db / 20.0)) / np.sqrt(2.0 * n_ch)
    N = Y_clean.shape[0]
    if rho <= 0.0:
        noise = rng.normal(0.0, sigma, size=(N, 2 * n_ch))
    else:
        g0_re = rng.normal(0.0, sigma, size=(N, 1))
        g0_im = rng.normal(0.0, sigma, size=(N, 1))
        gi_re = rng.normal(0.0, sigma, size=(N, n_ch))
        gi_im = rng.normal(0.0, sigma, size=(N, n_ch))
        c0, ci = np.sqrt(rho), np.sqrt(1.0 - rho)
        noise = np.hstack([c0 * g0_re + ci * gi_re, c0 * g0_im + ci * gi_im])
    Y = Y_clean + noise
    if remove_cm:
        re = Y[:, :n_ch] - np.mean(Y[:, :n_ch], axis=1, keepdims=True)
        im = Y[:, n_ch:] - np.mean(Y[:, n_ch:], axis=1, keepdims=True)
        Y = np.hstack([re, im])
    if Q.shape[1] > 0:
        # Note: Y_clean is already in P_perp; re-projecting keeps noise/drift residual strictly in P_perp subspace
        Y = Y - (Y @ Q) @ Q.T
    return Y


def quantize_1deg_complex(v_ref2: np.ndarray, ddv_fd_c: np.ndarray) -> np.ndarray:
    """Round complex phase of (v_ref2 + ddv_fd_c) and v_ref2 separately to nearest 1.0 deg (45.95 dB phase ceiling)."""
    v_tot = v_ref2 + ddv_fd_c
    ang_tot = np.deg2rad(np.round(np.rad2deg(np.angle(v_tot))))
    ang_ref = np.deg2rad(np.round(np.rad2deg(np.angle(v_ref2))))
    vt_q = np.abs(v_tot) * np.exp(1j * ang_tot)
    vr_q = np.abs(v_ref2) * np.exp(1j * ang_ref)
    return vt_q - vr_q


def tune_threshold_spec95(scores_neg: np.ndarray) -> float:
    """Smallest threshold achieving Spec >= 0.95 on validation negatives."""
    return float(np.quantile(scores_neg, 0.95))


def safe_auroc(y_true, scores) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def balanced_acc(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    recs = []
    for c in range(n_cls):
        mk = y_true == c
        if np.any(mk):
            recs.append(float(np.mean(y_pred[mk] == c)))
    return float(np.mean(recs)) if recs else float("nan")


def main():
    args = parse_args()
    t0 = time.perf_counter()
    lsc.ensure_dirs()
    rng_gen = np.random.default_rng(lsc.SEED + 1001)
    rng_test = np.random.default_rng(lsc.SEED + 2002)
    rng_mc = np.random.default_rng(lsc.SEED + 3003)

    print(f"=== STEP 2 (EXP B & C): n_tr={args.n_train}, n_va={args.n_val}, n_id={args.n_test_id}, n_ood={args.n_test_ood}, born={args.born_mode} ===", flush=True)

    grid, diel, s2 = sc.load_or_voxelize_4mm()
    lit_list, lit_meta = sc.load_all_15_cases()
    lit_cases = {c.case_id: c for c in lit_list}
    protos = sc.build_protocols(lsc.TARGET_PROTS)
    p_opp_obj = protos["opp_unique_d8"][0]
    center_xy = np.array(s2["belt_center_mm"], dtype=np.float64)

    base_store = dict(np.load(lsc.PRIOR_BASE_CACHE))
    prior_pert = dict(np.load(lsc.PRIOR_PERT_CACHE))
    extra_pert = dict(np.load(lsc.NEW_PERT_CACHE)) if lsc.NEW_PERT_CACHE.exists() else {}
    test_store = dict(np.load(lsc.NEW_TEST_CACHE)) if lsc.NEW_TEST_CACHE.exists() else {}

    def _load_pert_pair(gn, cond, pfx, di):
        if gn == "G2a":
            k1, k2 = f"{gn}_{cond}_{pfx}_d{di}_U1", f"{gn}_{cond}_{pfx}_d{di}_U2"
        else:
            k1, k2 = f"{gn}_{cond}_{pfx}_d{di}_v1_opp8", f"{gn}_{cond}_{pfx}_d{di}_v2_opp8"
        for st in (extra_pert, prior_pert):
            if k1 in st and k2 in st:
                return st[k1], st[k2]
        return None

    # 1. Load D1 baselines, projectors, and build BrainAdjointModel
    gam1_d1, gam2_d1 = sc.make_gammas(grid, diel, diel["bg_d1"])
    bases_d1 = {}
    projs_ext = {}
    bms = {}
    for gn in lsc.TARGET_GEOMS:
        prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
        b = {
            "U1": base_store[f"{gn}_D1_matched_U1"], "X1": base_store[f"{gn}_D1_matched_X1"],
            "U2": base_store[f"{gn}_D1_matched_U2"], "X2": base_store[f"{gn}_D1_matched_X2"],
            "X8_1": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X1"]),
            "X8_2": sc.x16_to_x8_dipoles(base_store[f"{gn}_D1_matched_X2"]),
            "gam1": gam1_d1, "gam2": gam2_d1, "z1": diel["z_yang_10k"], "z2": diel["z_yang_100k"],
        }
        bases_d1[gn] = b
        projs_ext[gn], _ = lsc.build_d1_projectors_extended(grid, diel, protos, gn, b, prots=prots_g)
        bms[gn] = lsc.BrainAdjointModel(grid, gam1_d1, gam2_d1, b["X1"], b["X2"], protos, prots_g)
    bm_geom = bms["G2a"]  # identical voxel grid/brain_xyz for both G2a & G2b

    # Log exact MW-Born verification alongside S_lin & face_born in expB_born_vs_nonlinear_check.json
    born_json_path = lsc.RES_DIR / "expB_born_vs_nonlinear_check.json"
    if born_json_path.exists() and lsc.PRIOR_CTR_CACHE.exists():
        born_j = json.loads(born_json_path.read_text())
        ctr_store_chk = dict(np.load(lsc.PRIOR_CTR_CACHE))
        c30_chk = born_j["center_xyz_mm"]
        for gn in lsc.TARGET_GEOMS:
            bm = bms[gn]
            b_idx_c, _ = bm.sphere_brain_indices(c30_chk, 30.0)
            v1_r = sc.extract_all_protocols(bases_d1[gn]["U1"], {p: protos[p] for p in bm.prot_names})
            v2_r = sc.extract_all_protocols(bases_d1[gn]["U2"], {p: protos[p] for p in bm.prot_names})
            for cid in lsc.TARGET_PATHS:
                cc = lit_cases[cid]
                g1i = sc.admittivity(cc.sigma_f1, cc.eps_r_f1, diel["f1_hz"], diel["eps0"])
                g2i = sc.admittivity(cc.sigma_f2, cc.eps_r_f2, diel["f2_hz"], diel["eps0"])
                dv1_mw, dv2_mw = mw_born_predict(bm, b_idx_c, g1i, g2i)
                for p in bm.prot_names:
                    if gn == "G2a":
                        v1_nl = sc.extract_all_protocols(ctr_store_chk[f"G2a_D1_30ctr_{cid}_U1"], {p: protos[p]})[p]
                        v2_nl = sc.extract_all_protocols(ctr_store_chk[f"G2a_D1_30ctr_{cid}_U2"], {p: protos[p]})[p]
                    else:
                        v1_nl = ctr_store_chk[f"G2b_D1_30ctr_{cid}_v1_opp8"]
                        v2_nl = ctr_store_chk[f"G2b_D1_30ctr_{cid}_v2_opp8"]
                    ddv_nl = sc.calibrate_ci_complex(v1_nl, v2_nl, v1_r[p], v2_r[p])["ddv_fd_c"]
                    ddv_mw = sc.calibrate_ci_complex(v1_r[p] + dv1_mw[p], v2_r[p] + dv2_mw[p], v1_r[p], v2_r[p])["ddv_fd_c"]
                    pr_, rr_ = sc.to_real(ddv_mw), sc.to_real(ddv_nl)
                    n_p, n_r = float(np.linalg.norm(pr_)), float(np.linalg.norm(rr_))
                    Qp_ = projs_ext[gn][p]["hard"]["J_pos_plus_zprop"]
                    pp, rp = sc.proj_perp_vec_real(Qp_, ddv_mw), sc.proj_perp_vec_real(Qp_, ddv_nl)
                    born_j["models"][gn]["checks"][f"{p}__{cid}"]["mw_born_fdC"] = {
                        "cos_sim_raw": float(np.dot(pr_, rr_) / max(n_p * n_r, 1e-30)),
                        "rel_diff_raw": float(np.linalg.norm(pr_ - rr_) / max(n_r, 1e-30)),
                        "mag_ratio_pred_over_nl": float(n_p / max(n_r, 1e-30)),
                        "cos_sim_pperp": float(np.dot(pp, rp) / max(np.linalg.norm(pp) * np.linalg.norm(rp), 1e-30)),
                        "rel_diff_pperp": float(np.linalg.norm(pp - rp) / max(np.linalg.norm(rp), 1e-30)),
                    }
        born_j["mw_born_note"] = "Maxwell-Wagner effective contrast dg_eff = 3*g_bg*(g_inc-g_bg)/(g_inc+2*g_bg) reduces finite-contrast Born error 3.3-9.9x with zero tuning and zero extra FVM solves."
        born_json_path.write_text(json.dumps(born_j, indent=2))

    # 2. Sample randomized train/val dictionaries (balanced across 3 pathologies & 2 tiers)
    def _sample_split(rng, n_tot, avoid_list=(), r_min_deep=0.0):
        samples = []
        for i in range(n_tot):
            cls_name = PATH_LIST[i % 3]
            tier = "deep_small" if (i // 3) % 2 == 0 else "mid_periph"
            sp_info = sample_valid_sphere(rng, bm_geom, center_xy, tier, None, avoid_list, r_min_deep=r_min_deep)
            pp = sample_pathology_params(rng, cls_name, diel, lit_cases, lit_meta)
            samples.append({**sp_info, **pp, "sample_idx": i})
        return samples

    t_gen = time.perf_counter()
    train_meta = _sample_split(rng_gen, args.n_train, r_min_deep=0.0)
    val_meta = _sample_split(rng_gen, args.n_val, r_min_deep=0.0)
    avoid_tv = [(s["cx_mm"], s["cy_mm"], s["cz_mm"]) for s in (train_meta + val_meta)]

    # Sample strictly held-out test_ID (balanced across 3 pathologies, 2 tiers, cycling 8 sectors)
    test_id_meta = []
    assert args.n_test_id % 3 == 0
    for i in range(args.n_test_id):
        cls_name = PATH_LIST[i % 3]
        tier = "deep_small" if (i // 3) % 2 == 0 else "mid_periph"
        sec = ((i // 6) * 3 + (i % 3) + (1 if tier == "mid_periph" else 0)) % 8
        sp_info = sample_valid_sphere(rng_test, bm_geom, center_xy, tier, sec, avoid_tv, r_min_deep=8.0)
        pp = sample_pathology_params(rng_test, cls_name, diel, lit_cases, lit_meta)
        test_id_meta.append({**sp_info, **pp, "split": "test_ID", "condition": "D1_matched", "test_idx": i})

    # Sample strictly held-out test_OOD (equally across D2_spongiosa, skull_0.5x, ring_z_plus4mm)
    ood_conds = ("D2_spongiosa", "skull_0.5x", "ring_z_plus4mm")
    test_ood_meta = []
    n_per_ood = args.n_test_ood // 3
    for ci, cond in enumerate(ood_conds):
        for j in range(n_per_ood):
            cls_name = PATH_LIST[j % 3]
            tier = "deep_small" if (j // 3) % 2 == 0 else "mid_periph"
            sec = (ci * 3 + j) % 8
            sp_info = sample_valid_sphere(rng_test, bm_geom, center_xy, tier, sec, avoid_tv, r_min_deep=8.0)
            pp = sample_pathology_params(rng_test, cls_name, diel, lit_cases, lit_meta)
            test_ood_meta.append({**sp_info, **pp, "split": "test_OOD", "condition": cond, "test_idx": ci * n_per_ood + j})

    print(f"  Sampled train={len(train_meta)}, val={len(val_meta)}, test_ID={len(test_id_meta)}, test_OOD={len(test_ood_meta)} in {time.perf_counter()-t_gen:.2f}s", flush=True)

    # Save exact test lesion metadata CSV (zero b_idx column)
    meta_cols = [
        "split", "test_idx", "condition", "pathology", "sub_bracket", "source_tag", "tier",
        "sector8", "quad4", "theta_deg", "r_mm", "cx_mm", "cy_mm", "cz_mm", "diam_mm",
        "n_brain", "n_geom", "wm_frac_brain", "gm_frac_brain", "csf_frac_geom", "skull_frac_geom", "scalp_air_frac_geom",
        "sigma_f1", "sigma_f2", "eps_r_f1", "eps_r_f2",
    ]
    df_tmeta = pd.DataFrame([{k: m[k] for k in meta_cols} for m in (test_id_meta + test_ood_meta)])
    df_tmeta.to_csv(lsc.RES_DIR / "expB_test_lesions_meta.csv", index=False)

    # 3. Synthesize fast D1 train & val complex ddv_fd_c vectors (normalized by ||v2_ref||_2)
    def _synth_split(gn: str, split_list: List[Dict]):
        bm = bms[gn]
        prots_g = bm.prot_names
        v1_r = sc.extract_all_protocols(bases_d1[gn]["U1"], {p: protos[p] for p in prots_g})
        v2_r = sc.extract_all_protocols(bases_d1[gn]["U2"], {p: protos[p] for p in prots_g})
        n2_r = {p: float(np.linalg.norm(v2_r[p])) for p in prots_g}
        out = {p: np.zeros((len(split_list), len(v2_r[p])), dtype=np.complex128) for p in prots_g}
        for i, m in enumerate(split_list):
            g1i = sc.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
            g2i = sc.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
            if args.born_mode == "mw_born":
                dv1, dv2 = mw_born_predict(bm, m["b_idx"], g1i, g2i)
            elif args.born_mode == "s_lin":
                dv1, dv2 = bm.predict_lin_adjoint(m["b_idx"], g1i, g2i)
            else:
                dv1, dv2 = bm.predict_face_born(m["b_idx"], g1i, g2i)
            for p in prots_g:
                ddv = sc.calibrate_ci_complex(v1_r[p] + dv1[p], v2_r[p] + dv2[p], v1_r[p], v2_r[p])["ddv_fd_c"]
                out[p][i] = ddv / n2_r[p]
        return out

    t_sy = time.perf_counter()
    ddv_train = {gn: _synth_split(gn, train_meta) for gn in lsc.TARGET_GEOMS}
    ddv_val = {gn: _synth_split(gn, val_meta) for gn in lsc.TARGET_GEOMS}
    print(f"  Synthesized MW-Born train/val dicts in {time.perf_counter()-t_sy:.2f}s", flush=True)

    # 4. Run EXACT nonlinear warm-started 3D FVM solves for test_ID & test_OOD (zero inverse crime!)
    warmed = False
    n_solves = 0
    n_fallbacks = 0
    max_rel_res = 0.0

    def _get_cond_bg(gn, cond):
        bg, dz = sc.get_bg_dict(diel, cond)
        g1, g2 = sc.make_gammas(grid, diel, bg)
        if cond == "D1_matched":
            if gn == "G2a":
                return {"g1": g1, "g2": g2, "dz": dz, "X1": bases_d1[gn]["X1"], "X2": bases_d1[gn]["X2"],
                        "U1": bases_d1[gn]["U1"], "U2": bases_d1[gn]["U2"]}
            v1_o = sc.extract_all_protocols(bases_d1[gn]["U1"], {"opp_unique_d8": protos["opp_unique_d8"]})["opp_unique_d8"]
            v2_o = sc.extract_all_protocols(bases_d1[gn]["U2"], {"opp_unique_d8": protos["opp_unique_d8"]})["opp_unique_d8"]
            return {"g1": g1, "g2": g2, "dz": dz, "X8_1": bases_d1[gn]["X8_1"], "X8_2": bases_d1[gn]["X8_2"],
                    "v1_o": v1_o, "v2_o": v2_o}
        if gn == "G2a":
            return {"g1": g1, "g2": g2, "dz": dz, "X1": base_store[f"G2a_{cond}_X1"], "X2": base_store[f"G2a_{cond}_X2"],
                    "U1": base_store[f"G2a_{cond}_U1"], "U2": base_store[f"G2a_{cond}_U2"]}
        return {"g1": g1, "g2": g2, "dz": dz, "X8_1": base_store[f"G2b_{cond}_X8_1"], "X8_2": base_store[f"G2b_{cond}_X8_2"],
                "v1_o": base_store[f"G2b_{cond}_v1_opp8"], "v2_o": base_store[f"G2b_{cond}_v2_opp8"]}

    def _solve_test_list(gn, split_list):
        nonlocal warmed, n_solves, n_fallbacks, max_rel_res
        th0, zs0, _ = sc.make_geom_coords(gn)
        prots_g = ("opp_unique_d8", "skip5_d6") if gn == "G2a" else ("opp_unique_d8",)
        cond_bgs = {c: _get_cond_bg(gn, c) for c in set(m["condition"] for m in split_list)}
        out = {p: np.zeros((len(split_list), len(protos[p][0].meas_mat.reshape(-1, 2))), dtype=np.complex128) for p in prots_g}
        ref2_out = {p: np.zeros_like(out[p]) for p in prots_g}

        t_s = time.perf_counter()
        for i, m in enumerate(split_list):
            cb = cond_bgs[m["condition"]]
            kp = f"{gn}_{m['split']}_{m['test_idx']}_{m['condition']}"
            if gn == "G2a":
                v1_r = sc.extract_all_protocols(cb["U1"], {p: protos[p] for p in prots_g})
                v2_r = sc.extract_all_protocols(cb["U2"], {p: protos[p] for p in prots_g})
                k1, k2 = f"{kp}_U1", f"{kp}_U2"
                if k1 in test_store and k2 in test_store:
                    U1, U2 = test_store[k1], test_store[k2]
                else:
                    patches, _ = sc.build_smooth_electrodes(grid, th0, zs0 + cb["dz"], 5.0, 5.0, diel["a_elec_m2"])
                    if not warmed:
                        try: sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, cb["g1"], patches, diel["z_yang_10k"]), grid.n_act, 16, omega=lsc.OMEGA, maxiter=2)
                        except Exception: pass
                        warmed = True
                    mk = sc.make_sphere_mask_brain(grid, [m["cx_mm"], m["cy_mm"], m["cz_mm"]], m["diam_mm"])
                    g1 = cb["g1"].copy(); g1[mk] = sc.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
                    g2 = cb["g2"].copy(); g2[mk] = sc.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
                    U1, _, s1 = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"]), grid.n_act, x0=cb["X1"].copy())
                    U2, _, s2s = sc.solve_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"]), grid.n_act, x0=cb["X2"].copy())
                    n_solves += 2
                    if s1.get("used_fallback_tol") or s2s.get("used_fallback_tol"):
                        n_fallbacks += 1
                    max_rel_res = max(max_rel_res, float(s1["max_rel_res"]), float(s2s["max_rel_res"]))
                    test_store[k1], test_store[k2] = U1, U2
                    if (i + 1) % 6 == 0:
                        np.savez(lsc.NEW_TEST_CACHE, **test_store)
                        print(f"    [{gn} {m['split']}] {i+1}/{len(split_list)} done ({time.perf_counter()-t_s:.1f}s, new_solves={n_solves})", flush=True)
                v1_t = sc.extract_all_protocols(U1, {p: protos[p] for p in prots_g})
                v2_t = sc.extract_all_protocols(U2, {p: protos[p] for p in prots_g})
            else:
                v1_r = {"opp_unique_d8": cb["v1_o"]}
                v2_r = {"opp_unique_d8": cb["v2_o"]}
                k1, k2 = f"{kp}_v1_opp8", f"{kp}_v2_opp8"
                if k1 in test_store and k2 in test_store:
                    v1_o, v2_o = test_store[k1], test_store[k2]
                else:
                    patches, _ = sc.build_smooth_electrodes(grid, th0, zs0 + cb["dz"], 5.0, 5.0, diel["a_elec_m2"])
                    if not warmed:
                        try: sc.solve_ssor_cocg_fast(sc.assemble_fvm_cem_complex(grid, cb["g1"], patches, diel["z_yang_10k"]), grid.n_act, 16, omega=lsc.OMEGA, maxiter=2)
                        except Exception: pass
                        warmed = True
                    mk = sc.make_sphere_mask_brain(grid, [m["cx_mm"], m["cy_mm"], m["cz_mm"]], m["diam_mm"])
                    g1 = cb["g1"].copy(); g1[mk] = sc.admittivity(m["sigma_f1"], m["eps_r_f1"], diel["f1_hz"], diel["eps0"])
                    g2 = cb["g2"].copy(); g2[mk] = sc.admittivity(m["sigma_f2"], m["eps_r_f2"], diel["f2_hz"], diel["eps0"])
                    v1_o, _, s1 = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g1, patches, diel["z_yang_10k"]), grid.n_act, cb["X8_1"].copy(), p_opp_obj)
                    v2_o, _, s2s = sc.solve_opp8_dipole_checked(sc.assemble_fvm_cem_complex(grid, g2, patches, diel["z_yang_100k"]), grid.n_act, cb["X8_2"].copy(), p_opp_obj)
                    n_solves += 2
                    if s1.get("used_fallback_tol") or s2s.get("used_fallback_tol"):
                        n_fallbacks += 1
                    max_rel_res = max(max_rel_res, float(s1["max_rel_res"]), float(s2s["max_rel_res"]))
                    test_store[k1], test_store[k2] = v1_o, v2_o
                    if (i + 1) % 6 == 0:
                        np.savez(lsc.NEW_TEST_CACHE, **test_store)
                        print(f"    [{gn} {m['split']}] {i+1}/{len(split_list)} done ({time.perf_counter()-t_s:.1f}s, new_solves={n_solves})", flush=True)
                v1_t = {"opp_unique_d8": v1_o}
                v2_t = {"opp_unique_d8": v2_o}

            for p in prots_g:
                n2r = float(np.linalg.norm(v2_r[p]))
                ddv = sc.calibrate_ci_complex(v1_t[p], v2_t[p], v1_r[p], v2_r[p])["ddv_fd_c"]
                out[p][i] = ddv / n2r
                ref2_out[p][i] = v2_r[p] / n2r
        np.savez(lsc.NEW_TEST_CACHE, **test_store)
        print(f"  [{gn} {split_list[0]['split']}] ALL {len(split_list)} exact NL solves ready in {time.perf_counter()-t_s:.1f}s", flush=True)
        return out, ref2_out

    ddv_id, ref2_id = {}, {}
    ddv_ood, ref2_ood = {}, {}
    for gn in lsc.TARGET_GEOMS:
        ddv_id[gn], ref2_id[gn] = _solve_test_list(gn, test_id_meta)
        ddv_ood[gn], ref2_ood[gn] = _solve_test_list(gn, test_ood_meta)

    # 5. Collect REAL nonlinear jitter-only healthy/null residuals from Exp A (n_j=5 -> 10 per cond!)
    null_id = {}
    null_id_ref2 = {}
    null_ood = {}
    null_ood_ref2 = {}
    for gn, pr in lsc.CONFIG_LIST:
        # D1 null (10 draws: 5 tang025 + 5 ax05)
        v1_r = sc.extract_all_protocols(bases_d1[gn]["U1"], {pr: protos[pr]})[pr]
        v2_r = sc.extract_all_protocols(bases_d1[gn]["U2"], {pr: protos[pr]})[pr]
        n2_r = float(np.linalg.norm(v2_r))
        vecs_d1, r2s_d1 = [], []
        for pfx in ("tang025", "ax05"):
            for di in range(5):
                pair = _load_pert_pair(gn, "D1_matched", pfx, di)
                if pair is not None:
                    u1p = sc.extract_all_protocols(pair[0], {pr: protos[pr]})[pr] if gn == "G2a" else pair[0]
                    u2p = sc.extract_all_protocols(pair[1], {pr: protos[pr]})[pr] if gn == "G2a" else pair[1]
                    vecs_d1.append(sc.calibrate_ci_complex(u1p, u2p, v1_r, v2_r)["ddv_fd_c"] / n2_r)
                    r2s_d1.append(v2_r / n2_r)
        null_id[(gn, pr)] = np.vstack(vecs_d1)
        null_id_ref2[(gn, pr)] = np.vstack(r2s_d1)

        vecs_ood, r2s_ood = [], []
        for cond in ood_conds:
            if gn == "G2a":
                v1_o = sc.extract_all_protocols(base_store[f"G2a_{cond}_U1"], {pr: protos[pr]})[pr]
                v2_o = sc.extract_all_protocols(base_store[f"G2a_{cond}_U2"], {pr: protos[pr]})[pr]
            else:
                v1_o = base_store[f"G2b_{cond}_v1_opp8"]
                v2_o = base_store[f"G2b_{cond}_v2_opp8"]
            n2_o = float(np.linalg.norm(v2_o))
            for pfx in ("tang025", "ax05"):
                for di in range(5):
                    pair = _load_pert_pair(gn, cond, pfx, di)
                    if pair is not None:
                        u1p = sc.extract_all_protocols(pair[0], {pr: protos[pr]})[pr] if gn == "G2a" else pair[0]
                        u2p = sc.extract_all_protocols(pair[1], {pr: protos[pr]})[pr] if gn == "G2a" else pair[1]
                        vecs_ood.append(sc.calibrate_ci_complex(u1p, u2p, v1_o, v2_o)["ddv_fd_c"] / n2_o)
                        r2s_ood.append(v2_o / n2_o)
        null_ood[(gn, pr)] = np.vstack(vecs_ood)
        null_ood_ref2[(gn, pr)] = np.vstack(r2s_ood)

    # Label arrays
    def _labels(mlist):
        return {
            "y_path": np.array([PATH_TO_IDX[m["pathology"]] for m in mlist], dtype=int),
            "y_bin2": np.array([PATH_TO_BIN[m["pathology"]] for m in mlist], dtype=int),
            "y_sec8": np.array([m["sector8"] for m in mlist], dtype=int),
            "y_quad4": np.array([m["quad4"] for m in mlist], dtype=int),
            "y_th_deg": np.array([m["theta_deg"] for m in mlist], dtype=float),
            "y_cos": np.cos(np.deg2rad([m["theta_deg"] for m in mlist])),
            "y_sin": np.sin(np.deg2rad([m["theta_deg"] for m in mlist])),
            "y_r": np.array([m["r_mm"] for m in mlist], dtype=float),
            "tier": np.array([m["tier"] for m in mlist]),
            "cond": np.array([m.get("condition", "D1_matched") for m in mlist]),
        }

    lbl_tr = _labels(train_meta)
    lbl_va = _labels(val_meta)
    lbl_id = _labels(test_id_meta)
    lbl_ood = _labels(test_ood_meta)

    # 6. Train / Val / Test-ID / Test-OOD leak-free ML evaluation!
    all_rows = []
    cm_store = {}
    expC_rows = []

    def _proj_mat(Q, cplx_mat):
        R = np.hstack([np.real(cplx_mat), np.imag(cplx_mat)])
        return R if Q.shape[1] == 0 else R - (R @ Q) @ Q.T

    def _unit_rows(X):
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-30)

    def _tile_mc(mat, n_mc):
        return np.tile(mat, (n_mc, 1))

    for gn, pr in lsc.CONFIG_LIST:
        cfg_name = f"{gn}_{pr}"
        Q = projs_ext[gn][pr]["hard"]["J_pos_plus_zprop"]
        n_ch = ddv_train[gn][pr].shape[1]
        v1_ref = sc.extract_all_protocols(bases_d1[gn]["U1"], {pr: protos[pr]})[pr]
        v2_ref = sc.extract_all_protocols(bases_d1[gn]["U2"], {pr: protos[pr]})[pr]
        u_pos = build_unit_uniform_brain_response(bms[gn], pr, v1_ref, v2_ref, Q, diel)

        P_tr = _proj_mat(Q, ddv_train[gn][pr])
        P_va = _proj_mat(Q, ddv_val[gn][pr])
        P_id = _proj_mat(Q, ddv_id[gn][pr])
        P_ood = _proj_mat(Q, ddv_ood[gn][pr])
        P_null_id = _proj_mat(Q, null_id[(gn, pr)])
        P_null_ood = _proj_mat(Q, null_ood[(gn, pr)])
        P_null_tr = np.zeros_like(P_tr)
        P_null_va = np.zeros_like(P_va)

        # Build SNR conditions to evaluate
        eval_snrs = [(s, 1, s, f"K1_{int(s)}dB") for s in SNR_SWEEP_DB]
        if pr == "opp_unique_d8":
            eval_snrs.append((70.0, 2, 70.0 + 10.0 * np.log10(2.0), "eqtime70_opp8_K2"))
        else:
            eval_snrs.append((70.0, 1, 70.0, "eqtime70_skip5_K1"))
        eval_snrs.append((60.0, 64, 60.0 + 10.0 * np.log10(64.0), "K64_ideal_lb_from60"))

        cm_store[cfg_name] = {}
        n_mc = int(args.n_mc_test)

        # Azimuth valid masks (r >= 8 mm for meaningful angle!)
        m_az_tr = lbl_tr["y_r"] >= 8.0
        m_az_va = lbl_va["y_r"] >= 8.0
        m_az_id = lbl_id["y_r"] >= 8.0
        m_az_ood = lbl_ood["y_r"] >= 8.0

        for snr_b, k_eq, snr_eff, snr_tag in eval_snrs:
            # Draw noisy realizations (train=1, val=1, test=n_mc tiled!)
            Xtr = add_white_noise_proj(rng_mc, P_tr, Q, n_ch, snr_eff)
            Xva = add_white_noise_proj(rng_mc, P_va, Q, n_ch, snr_eff)
            Ntr = add_white_noise_proj(rng_mc, P_null_tr, Q, n_ch, snr_eff)
            Nva = add_white_noise_proj(rng_mc, P_null_va, Q, n_ch, snr_eff)

            Xid = add_white_noise_proj(rng_mc, _tile_mc(P_id, n_mc), Q, n_ch, snr_eff)
            Xood = add_white_noise_proj(rng_mc, _tile_mc(P_ood, n_mc), Q, n_ch, snr_eff)
            Nid = add_white_noise_proj(rng_mc, _tile_mc(P_null_id, max(n_mc, 20)), Q, n_ch, snr_eff)
            Nood = add_white_noise_proj(rng_mc, _tile_mc(P_null_ood, max(n_mc // 2, 10)), Q, n_ch, snr_eff)

            # Binary detection (GLRT ||x||_2, threshold tuned strictly on val negatives @ Spec>=0.95)
            s_bin_tr = np.linalg.norm(Xtr, axis=1); sn_tr = np.linalg.norm(Ntr, axis=1)
            s_bin_va = np.linalg.norm(Xva, axis=1); sn_va = np.linalg.norm(Nva, axis=1)
            s_bin_id = np.linalg.norm(Xid, axis=1); sn_id = np.linalg.norm(Nid, axis=1)
            s_bin_ood = np.linalg.norm(Xood, axis=1); sn_ood = np.linalg.norm(Nood, axis=1)
            th_95 = tune_threshold_spec95(sn_va)

            # Unit-normalized directional inputs for localization
            Utr, Uva, Uid, Uood = _unit_rows(Xtr), _unit_rows(Xva), _unit_rows(Xid), _unit_rows(Xood)

            # Ridge for (cos th, sin th) tuned strictly on val (r >= 8 mm)
            best_a_az, best_mae = None, 1e9
            Ycs_tr = np.column_stack([lbl_tr["y_cos"], lbl_tr["y_sin"]])
            for al in RIDGE_ALPHAS:
                reg = Ridge(alpha=al).fit(Utr[m_az_tr], Ycs_tr[m_az_tr])
                pva = reg.predict(Uva[m_az_va])
                pth = np.rad2deg(np.arctan2(pva[:, 1], pva[:, 0])) % 360.0
                mae = float(np.median(circ_angle_err_deg(pth, lbl_va["y_th_deg"][m_az_va])))
                if mae < best_mae:
                    best_mae, best_a_az = mae, al
            reg_az = Ridge(alpha=best_a_az).fit(Utr[m_az_tr], Ycs_tr[m_az_tr])

            # Ridge for radial distance r_mm (unit vec + log norm)
            def _rfeat(X, U):
                return np.hstack([U, np.log10(np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)])
            sc_r = StandardScaler().fit(_rfeat(Xtr, Utr))
            best_a_r, best_re = None, 1e9
            for al in RIDGE_ALPHAS:
                rr = Ridge(alpha=al).fit(sc_r.transform(_rfeat(Xtr, Utr)), lbl_tr["y_r"])
                re = float(np.median(np.abs(rr.predict(sc_r.transform(_rfeat(Xva, Uva))) - lbl_va["y_r"])))
                if re < best_re:
                    best_re, best_a_r = re, al
            reg_r = Ridge(alpha=best_a_r).fit(sc_r.transform(_rfeat(Xtr, Utr)), lbl_tr["y_r"])

            # LogReg for sector8 (tuned strictly on val)
            best_c_s8, best_acc_s8 = None, -1.0
            for cval in LOGREG_CS:
                clf = LogisticRegression(C=cval, max_iter=500).fit(Utr[m_az_tr], lbl_tr["y_sec8"][m_az_tr])
                acc = float(np.mean(clf.predict(Uva[m_az_va]) == lbl_va["y_sec8"][m_az_va]))
                if acc > best_acc_s8:
                    best_acc_s8, best_c_s8 = acc, cval
            clf_s8 = LogisticRegression(C=best_c_s8, max_iter=500).fit(Utr[m_az_tr], lbl_tr["y_sec8"][m_az_tr])

            # Subtype 2-class (clot vs conductive) & 3-class (clot vs GBM vs edema):
            # Physics-aligned rotation-invariant linear LogReg (6-d complex + polarity summary!)
            Ftr_p = extract_subtype_features(Xtr, u_pos)
            Fva_p = extract_subtype_features(Xva, u_pos)
            Fid_p = extract_subtype_features(Xid, u_pos)
            Food_p = extract_subtype_features(Xood, u_pos)
            sc_sub = StandardScaler().fit(Ftr_p)
            Ftr_s, Fva_s, Fid_s, Food_s = sc_sub.transform(Ftr_p), sc_sub.transform(Fva_p), sc_sub.transform(Fid_p), sc_sub.transform(Food_p)

            best_c_b2, best_b2 = None, -1.0
            for cval in LOGREG_CS:
                c2 = LogisticRegression(C=cval, class_weight="balanced", max_iter=500).fit(Ftr_s, lbl_tr["y_bin2"])
                ba = balanced_acc(lbl_va["y_bin2"], c2.predict(Fva_s), 2)
                if ba > best_b2:
                    best_b2, best_c_b2 = ba, cval
            clf_b2 = LogisticRegression(C=best_c_b2, class_weight="balanced", max_iter=500).fit(Ftr_s, lbl_tr["y_bin2"])

            best_c_m3, best_m3 = None, -1.0
            for cval in LOGREG_CS:
                c3 = LogisticRegression(C=cval, class_weight="balanced", max_iter=500).fit(Ftr_s, lbl_tr["y_path"])
                ba = balanced_acc(lbl_va["y_path"], c3.predict(Fva_s), 3)
                if ba > best_m3:
                    best_m3, best_c_m3 = ba, cval
            clf_m3 = LogisticRegression(C=best_c_m3, class_weight="balanced", max_iter=500).fit(Ftr_s, lbl_tr["y_path"])

            # Also raw-vector baseline for 2-class to prove why physics-aligned features matter
            clf_b2_raw = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300).fit(Utr, lbl_tr["y_bin2"])

            def _eval_split(split_name, subset_name, X, U, F_s, s_pos, s_neg, lbl, rep=1):
                if rep > 1:
                    y_s8 = np.tile(lbl["y_sec8"], rep)
                    y_q4 = np.tile(lbl["y_quad4"], rep)
                    y_th = np.tile(lbl["y_th_deg"], rep)
                    y_r = np.tile(lbl["y_r"], rep)
                    y_b2 = np.tile(lbl["y_bin2"], rep)
                    y_p3 = np.tile(lbl["y_path"], rep)
                    tier_a = np.tile(lbl["tier"], rep)
                else:
                    y_s8, y_q4, y_th, y_r, y_b2, y_p3, tier_a = (
                        lbl["y_sec8"], lbl["y_quad4"], lbl["y_th_deg"], lbl["y_r"], lbl["y_bin2"], lbl["y_path"], lbl["tier"]
                    )
                if subset_name == "all":
                    mk = np.ones(len(y_r), dtype=bool)
                else:
                    mk = tier_a == subset_name
                mk_az = mk & (y_r >= 8.0)

                # Binary metrics (against full split negatives!)
                yb_all = np.concatenate([np.ones(int(mk.sum()), dtype=int), np.zeros(len(s_neg), dtype=int)])
                sb_all = np.concatenate([s_pos[mk], s_neg])
                auroc = safe_auroc(yb_all, sb_all)
                rec95 = float(np.mean(s_pos[mk] >= th_95))
                spec_actual = float(np.mean(s_neg < th_95))

                # Localization metrics (r >= 8 mm)
                p_s8 = clf_s8.predict(U[mk_az])
                cd = circ_sector_dist(p_s8, y_s8[mk_az], 8)
                s8_acc = float(np.mean(cd == 0))
                s8_pm1 = float(np.mean(cd <= 1))
                q4_acc = float(np.mean(np.array([angle_to_quad4(x) for x in p_s8]) == y_q4[mk_az]))

                p_cs = reg_az.predict(U[mk_az])
                p_th = np.rad2deg(np.arctan2(p_cs[:, 1], p_cs[:, 0])) % 360.0
                ang_err = circ_angle_err_deg(p_th, y_th[mk_az])
                mae_ang = float(np.median(ang_err))
                mean_ang = float(np.mean(ang_err))

                # Radial error
                p_rad = reg_r.predict(sc_r.transform(_rfeat(X[mk], U[mk])))
                mae_r = float(np.median(np.abs(p_rad - y_r[mk])))

                # Subtype metrics
                pb2 = clf_b2.predict(F_s[mk])
                pb2_raw = clf_b2_raw.predict(U[mk])
                pm3 = clf_m3.predict(F_s[mk])

                all_rows.append({
                    "geometry": gn, "protocol": pr, "config": cfg_name, "born_mode": args.born_mode,
                    "snr_tag": snr_tag, "snr_base_dB": snr_b, "K_equiv": k_eq, "snr_eff_dB": round(snr_eff, 3),
                    "split": split_name, "tier_subset": subset_name,
                    "n_pos": int(mk.sum()), "n_neg": int(len(s_neg)),
                    "best_alpha_az": best_a_az, "best_C_s8": best_c_s8, "best_C_b2": best_c_b2, "best_C_m3": best_c_m3,
                    "val_th_spec95": th_95, "actual_spec": spec_actual,
                    "bin_auroc": auroc, "bin_rec_at_spec95": rec95,
                    "acc_sec8": s8_acc, "acc_sec8_pm1": s8_pm1, "acc_quad4": q4_acc,
                    "med_ang_err_deg": mae_ang, "mean_ang_err_deg": mean_ang, "med_rad_err_mm": mae_r,
                    "sub2_bal_acc": balanced_acc(y_b2[mk], pb2, 2),
                    "sub2_acc": float(np.mean(pb2 == y_b2[mk])),
                    "sub2_raw_lin_bal_acc": balanced_acc(y_b2[mk], pb2_raw, 2),
                    "sub3_bal_acc": balanced_acc(y_p3[mk], pm3, 3),
                    "sub3_acc": float(np.mean(pm3 == y_p3[mk])),
                })
                return p_s8, y_s8[mk_az], pb2, y_b2[mk], pm3, y_p3[mk]

            for sname, X, U, Fs, sp_, sn_, lb, rep in [
                ("train", Xtr, Utr, Ftr_s, s_bin_tr, sn_tr, lbl_tr, 1),
                ("val", Xva, Uva, Fva_s, s_bin_va, sn_va, lbl_va, 1),
                ("test_ID", Xid, Uid, Fid_s, s_bin_id, sn_id, lbl_id, n_mc),
                ("test_OOD", Xood, Uood, Food_s, s_bin_ood, sn_ood, lbl_ood, n_mc),
            ]:
                for tsub in ("all", "deep_small", "mid_periph"):
                    ps8, ys8, pb2, yb2, pm3, yp3 = _eval_split(sname, tsub, X, U, Fs, sp_, sn_, lb, rep)
                    if tsub == "all" and sname in ("test_ID", "test_OOD") and snr_tag in ("K1_70dB", "K1_75dB", "eqtime70_opp8_K2", "eqtime70_skip5_K1", "K64_ideal_lb_from60"):
                        def _cm(yt, yp, nc):
                            m = np.zeros((nc, nc), dtype=int)
                            for a, b in zip(yt, yp):
                                m[a, b] += 1
                            return m.tolist()
                        cm_store[cfg_name][f"{snr_tag}__{sname}"] = {
                            "cm_2class": _cm(yb2, pb2, 2),
                            "cm_3class": _cm(yp3, pm3, 3),
                            "cm_sector8": _cm(ys8, ps8, 8),
                        }

            # --- EXP C: Correlated Drift & 1 deg Phase Quantization (at SNR 65, 70, 75 dB!) ---
            if snr_tag in ("K1_65dB", "K1_70dB", "K1_75dB"):
                for rho in (0.0, 0.5, 0.8):
                    for cm_rem in (False, True):
                        if rho == 0.0 and cm_rem:
                            continue
                        for sname, P_pos, P_neg, lb in [
                            ("test_ID", P_id, P_null_id, lbl_id),
                            ("test_OOD", P_ood, P_null_ood, lbl_ood),
                        ]:
                            Xp = add_correlated_noise_real(rng_mc, _tile_mc(P_pos, n_mc), Q, n_ch, snr_eff, rho, cm_rem)
                            Xn = add_correlated_noise_real(rng_mc, _tile_mc(P_neg, max(n_mc // 2, 10)), Q, n_ch, snr_eff, rho, cm_rem)
                            Up = _unit_rows(Xp)
                            Fp_s = sc_sub.transform(extract_subtype_features(Xp, u_pos))
                            sp_c = np.linalg.norm(Xp, axis=1)
                            sn_c = np.linalg.norm(Xn, axis=1)
                            yb_c = np.concatenate([np.ones(len(sp_c), dtype=int), np.zeros(len(sn_c), dtype=int)])
                            ys8 = np.tile(lb["y_sec8"], n_mc)
                            yb2 = np.tile(lb["y_bin2"], n_mc)
                            yp3 = np.tile(lb["y_path"], n_mc)
                            ps8 = clf_s8.predict(Up)
                            expC_rows.append({
                                "geometry": gn, "protocol": pr, "config": cfg_name,
                                "snr_dB": snr_eff, "split": sname, "ablation": f"corr_rho{rho:.1f}_{'cm_rem' if cm_rem else 'raw'}",
                                "rho": rho, "cm_removed": cm_rem, "phase_quant_deg": 0.0,
                                "bin_auroc": safe_auroc(yb_c, np.concatenate([sp_c, sn_c])),
                                "acc_sec8": float(np.mean(ps8 == ys8)),
                                "acc_sec8_pm1": float(np.mean(circ_sector_dist(ps8, ys8, 8) <= 1)),
                                "sub2_bal_acc": balanced_acc(yb2, clf_b2.predict(Fp_s), 2),
                                "sub3_bal_acc": balanced_acc(yp3, clf_m3.predict(Fp_s), 3),
                            })

                # 1 deg phase quantization ablation (45.95 dB phase ceiling) — ONCE at 75 dB (and 70 dB)
                if snr_tag in ("K1_70dB", "K1_75dB"):
                    for sname, ddv_mat, r2_mat, P_neg, lb in [
                        ("test_ID", ddv_id[gn][pr], ref2_id[gn][pr], P_null_id, lbl_id),
                        ("test_OOD", ddv_ood[gn][pr], ref2_ood[gn][pr], P_null_ood, lbl_ood),
                    ]:
                        # Quantize angle(v2_ref + ddv_fd_c) and angle(v2_ref) to 1.0 deg before P_perp!
                        ddv_q = np.vstack([quantize_1deg_complex(r2_mat[i], ddv_mat[i]) for i in range(len(ddv_mat))])
                        Pq = _proj_mat(Q, ddv_q)
                        Xq = add_white_noise_proj(rng_mc, _tile_mc(Pq, n_mc), Q, n_ch, snr_eff)
                        # Quantize null frames too using each null frame's own matching v2_ref!
                        n_r2_mat = (null_id_ref2 if sname == "test_ID" else null_ood_ref2)[(gn, pr)]
                        n_ddv_mat = (null_id if sname == "test_ID" else null_ood)[(gn, pr)]
                        ddv_nq = np.vstack([quantize_1deg_complex(n_r2_mat[i], n_ddv_mat[i]) for i in range(len(P_neg))])
                        Pnq = _proj_mat(Q, ddv_nq)
                        Xnq = add_white_noise_proj(rng_mc, _tile_mc(Pnq, max(n_mc // 2, 10)), Q, n_ch, snr_eff)

                        Uq = _unit_rows(Xq)
                        Fq_s = sc_sub.transform(extract_subtype_features(Xq, u_pos))
                        sp_q, sn_q = np.linalg.norm(Xq, axis=1), np.linalg.norm(Xnq, axis=1)
                        yb_q = np.concatenate([np.ones(len(sp_q), dtype=int), np.zeros(len(sn_q), dtype=int)])
                        ys8 = np.tile(lb["y_sec8"], n_mc)
                        yb2 = np.tile(lb["y_bin2"], n_mc)
                        yp3 = np.tile(lb["y_path"], n_mc)
                        ps8 = clf_s8.predict(Uq)
                        expC_rows.append({
                            "geometry": gn, "protocol": pr, "config": cfg_name,
                            "snr_dB": snr_eff, "split": sname, "ablation": "phase_quant_1deg",
                            "rho": 0.0, "cm_removed": False, "phase_quant_deg": 1.0,
                            "bin_auroc": safe_auroc(yb_q, np.concatenate([sp_q, sn_q])),
                            "acc_sec8": float(np.mean(ps8 == ys8)),
                            "acc_sec8_pm1": float(np.mean(circ_sector_dist(ps8, ys8, 8) <= 1)),
                            "sub2_bal_acc": balanced_acc(yb2, clf_b2.predict(Fq_s), 2),
                            "sub3_bal_acc": balanced_acc(yp3, clf_m3.predict(Fq_s), 3),
                        })

        print(f"  [ML+ExpC] {cfg_name} complete (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    df_m = pd.DataFrame(all_rows)
    df_c = pd.DataFrame(expC_rows)
    df_m.to_csv(lsc.RES_DIR / "expB_metrics_all_splits.csv", index=False)
    df_c.to_csv(lsc.RES_DIR / "expC_drift_and_quant_stress.csv", index=False)

    cm_payload = {
        "labels_2class": ["hem_clot", "conductive(GBM+edema)"],
        "labels_3class": list(PATH_LIST),
        "labels_sector8": [f"S{i}({i*45}deg)" for i in range(8)],
        "chance_baselines": {"sector8": 0.125, "quad4": 0.25, "sub3": 1.0 / 3.0, "sub2": 0.50},
        "born_mode": args.born_mode,
        "counts": {
            "n_train": len(train_meta), "n_val": len(val_meta),
            "n_test_id": len(test_id_meta), "n_test_ood": len(test_ood_meta),
            "n_null_id": int(null_id[("G2a", "opp_unique_d8")].shape[0]),
            "n_null_ood": int(null_ood[("G2a", "opp_unique_d8")].shape[0]),
            "n_mc_test": args.n_mc_test,
        },
        "solver_stats": {
            "n_solves_new": n_solves,
            "fallback_tol_count": n_fallbacks,
            "max_rel_res": max_rel_res,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "rss_mb_end": round(sc.get_rss_mb(), 1),
        },
        "matrices": cm_store,
    }
    (lsc.RES_DIR / "expB_confusion_matrices.json").write_text(json.dumps(cm_payload, indent=2))

    # Print crisp executive summaries
    print("\n=== EXP B SUMMARY: SNR=75 dB (tier=all) — train / val / test_ID / test_OOD ===", flush=True)
    for cfg_name in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        print(f"\n  {cfg_name}:")
        sub = df_m[(df_m["config"] == cfg_name) & (df_m["snr_tag"] == "K1_75dB") & (df_m["tier_subset"] == "all")]
        for _, r in sub.iterrows():
            print(f"    {r['split']:9s}: AUROC={r['bin_auroc']:.3f} R@95={r['bin_rec_at_spec95']:.3f} | "
                  f"S8={r['acc_sec8']:.3f}(±1:{r['acc_sec8_pm1']:.3f},Q4:{r['acc_quad4']:.3f}) MAE={r['med_ang_err_deg']:4.1f}° rMAE={r['med_rad_err_mm']:4.1f}mm | "
                  f"2cls={r['sub2_bal_acc']:.3f}(raw:{r['sub2_raw_lin_bal_acc']:.3f}) 3cls={r['sub3_bal_acc']:.3f}")

    print("\n=== EXP C SUMMARY: test_ID @ 75 dB ===", flush=True)
    for cfg_name in ("G2a_opp_unique_d8", "G2a_skip5_d6", "G2b_opp_unique_d8"):
        print(f"  {cfg_name}:")
        sub = df_c[(df_c["config"] == cfg_name) & (df_c["snr_dB"] == 75.0) & (df_c["split"] == "test_ID")]
        for _, r in sub.iterrows():
            print(f"    {r['ablation']:18s}: AUROC={r['bin_auroc']:.3f} S8={r['acc_sec8']:.3f} 2cls={r['sub2_bal_acc']:.3f} 3cls={r['sub3_bal_acc']:.3f}")

    print(f"\nEXP B & C DONE in {time.perf_counter()-t0:.1f}s | new_solves={n_solves} | fallbacks={n_fallbacks} | max_res={max_rel_res:.2e}", flush=True)


if __name__ == "__main__":
    main()
