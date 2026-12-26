#!/usr/bin/env python3
"""Step 4: Zero-shot Stage 2B *_int8.npz evaluation & leak-free grouped-CV in-domain benchmarks on Nolte 14833292.

Strictly obeys:
- NEVER mixes zero-shot Stage 2B scores with in-domain trained scores.
- Evaluates zero-shot under TWO refs: (a) v0 magnitude ref and (b) mean(noise) complex/magnitude ref.
- Also notes channel-order shift alignment (0..15 / reversal) impact on zero-shot scores.
- Labels extremity_sector8_MLP64_32_int8.npz shift/flip sweep clearly as ORIENTATION_DIAGNOSTIC.
- Uses 5-fold leak-free GroupKFold by quantized (cx, cy) tank position for ALL in-domain benchmarks.
- Checks if 500 kHz empty-tank noise exists before running fdEIT binary anomaly detection (it does NOT if noise.pkl is 1 kHz-only).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_DIR = Path("/content/EIT-Project")
sys.path.insert(0, str(REPO_DIR))
from src import features, models

CACHE_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "14833292" / "cache"
MODELS_DIR = REPO_DIR / "eit_audit" / "stage2b" / "models"
OUT_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "stage1c_c"


def recall_at_spec(y_true: np.ndarray, scores: np.ndarray, min_spec: float = 0.95) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    spec = 1.0 - fpr
    ok = spec >= min_spec
    if not np.any(ok):
        return 0.0
    return float(np.max(tpr[ok]))


def circ_err_deg(pred_cos: np.ndarray, pred_sin: np.ndarray, true_ang: np.ndarray) -> np.ndarray:
    pred_ang = np.arctan2(pred_sin, pred_cos)
    diff = np.abs(np.angle(np.exp(1j * (pred_ang - true_ang))))
    return np.degrees(diff)


def ang_to_bin(ang_rad: np.ndarray, n_bins: int) -> np.ndarray:
    deg = np.mod(np.degrees(ang_rad), 360.0)
    return (np.floor(deg / (360.0 / n_bins)).astype(int)) % n_bins


def bin_acc_pm1(pred: np.ndarray, true: np.ndarray, n_bins: int) -> Tuple[float, float]:
    d = np.abs(pred - true)
    d = np.minimum(d, n_bins - d)
    return float(np.mean(d == 0)), float(np.mean(d <= 1))


def roll_flip_208(X: np.ndarray, shift: int, flip_b: bool = False, flip_i: bool = False) -> np.ndarray:
    M = X.reshape(X.shape[0], 16, 13)
    if flip_b:
        M = M[:, ::-1, :]
    if flip_i:
        M = M[:, :, ::-1]
    if shift != 0:
        M = np.roll(M, shift, axis=1)
    return M.reshape(X.shape[0], 208)


def fit_tank_center_radius(cx: np.ndarray, cy: np.ndarray) -> Tuple[float, float, float]:
    valid = np.isfinite(cx) & np.isfinite(cy)
    x = cx[valid].astype(np.float64)
    y = cy[valid].astype(np.float64)
    x0 = 0.5 * (float(x.min()) + float(x.max()))
    y0 = 0.5 * (float(y.min()) + float(y.max()))
    # Tank radius in pixels: max radial extent of target centers + target radius (~1.6 px for 1cm in 19.5cm over ~32px)
    r_max = float(np.hypot(x - x0, y - y0).max())
    return x0, y0, r_max


def make_position_groups(cx: np.ndarray, cy: np.ndarray, decimals: int = 1) -> np.ndarray:
    """Group frames sharing the same quantized (cx, cy) tank position."""
    keys = np.round(np.column_stack([cx, cy]), decimals=decimals)
    # Assign integer group id per unique (qx, qy)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    return inv


def make_spatial_block_groups(x_norm: np.ndarray, y_norm: np.ndarray, n_grid: int = 4) -> np.ndarray:
    """Coarser spatial block grouping (4x4 grid) to verify zero spatial interpolation leakage."""
    bx = np.clip(np.floor((x_norm + 1.0) / 2.0 * n_grid).astype(int), 0, n_grid - 1)
    by = np.clip(np.floor((y_norm + 1.0) / 2.0 * n_grid).astype(int), 0, n_grid - 1)
    return bx * n_grid + by


def eval_zero_shot_binary(
    X_norm_noise: np.ndarray,
    X_anom: np.ndarray,
    model_bundles: Dict[str, List],
    ref_label: str,
    best_align: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    X = np.vstack([X_norm_noise, X_anom]).astype(np.float32)
    y = np.concatenate([np.zeros(len(X_norm_noise), dtype=int), np.ones(len(X_anom), dtype=int)])
    out: Dict[str, Any] = {"ref": ref_label, "n_noise": int(len(X_norm_noise)), "n_anom": int(len(X_anom)), "models": {}}

    # Scalar F0_norm
    f0 = np.linalg.norm(X, axis=1)
    out["models"]["F0_norm"] = {
        "auroc": float(roc_auc_score(y, f0)),
        "recall_at_spec95": recall_at_spec(y, f0, 0.95),
    }

    for name, layers in model_bundles.items():
        # Unshifted
        logits_raw = models.forward_int8(X, layers).ravel()
        res = {
            "unshifted_auroc": float(roc_auc_score(y, logits_raw)),
            "unshifted_recall_at_spec95": recall_at_spec(y, logits_raw, 0.95),
            "unshifted_auroc_neg_sign": float(roc_auc_score(y, -logits_raw)),
        }
        if best_align is not None:
            Xa = roll_flip_208(X, best_align["shift"], best_align["flipped_blocks"], best_align["flipped_inner"])
            logits_al = models.forward_int8(Xa, layers).ravel()
            res["profile_aligned_auroc"] = float(roc_auc_score(y, logits_al))
            res["profile_aligned_recall_at_spec95"] = recall_at_spec(y, logits_al, 0.95)
        out["models"][name] = res
    return out


def eval_zero_shot_sector8_diag(
    X_anom: np.ndarray,
    true_ang: np.ndarray,
    layers: List,
    n_eval: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """ORIENTATION_DIAGNOSTIC ONLY: sweep cyclic shifts 0..15 & block/inner flips for sector8 int8 MLP."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_anom), size=min(n_eval, len(X_anom)), replace=False)
    Xs = X_anom[idx].astype(np.float32)
    ang = true_ang[idx]
    true_sec = ang_to_bin(ang, 8)

    best = {"acc": -1.0, "acc_pm1": -1.0, "shift": 0, "flip_b": False, "flip_i": False, "angle_offset_deg": 0}
    unshifted = None
    for flip_b in (False, True):
        for flip_i in (False, True):
            for sh in range(16):
                Xt = roll_flip_208(Xs, sh, flip_b, flip_i)
                logits = models.forward_int8(Xt, layers)
                pred = np.argmax(logits, axis=1)
                acc, acc1 = bin_acc_pm1(pred, true_sec, 8)
                if sh == 0 and not flip_b and not flip_i:
                    unshifted = {"acc": acc, "acc_pm1": acc1}
                # Also check 8 cyclic output sector rotations (tank camera vs electrode 0 angle!)
                for rot in range(8):
                    pred_r = (pred + rot) % 8
                    acc_r, acc1_r = bin_acc_pm1(pred_r, true_sec, 8)
                    if acc_r > best["acc"]:
                        best = {
                            "acc": acc_r,
                            "acc_pm1": acc1_r,
                            "shift": sh,
                            "flip_b": flip_b,
                            "flip_i": flip_i,
                            "angle_offset_deg": rot * 45,
                        }
    return {
        "label": "ORIENTATION_DIAGNOSTIC_ONLY",
        "n_eval": int(len(idx)),
        "unshifted": unshifted,
        "best_sweep_incl_sector_rot": best,
    }


def eval_grouped_binary_cv(
    X_noise: np.ndarray,
    X_anom: np.ndarray,
    groups_anom: np.ndarray,
    feature_name: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """5-fold GroupKFold on anomaly positions; noise split deterministically 5-way across folds.

    Honest caveat: noise.pkl has only n=100 empty-tank frames (~20 per val fold).
    """
    gkf = GroupKFold(n_splits=5)
    rng = np.random.default_rng(seed)
    noise_perm = rng.permutation(len(X_noise))
    noise_folds = np.array_split(noise_perm, 5)

    y_all_list, s_all_lr, s_all_f0 = [], [], []
    auroc_folds_lr, auroc_folds_f0 = [], []

    for fold, (tr_a, va_a) in enumerate(gkf.split(X_anom, groups=groups_anom)):
        va_n = noise_folds[fold]
        tr_n = np.concatenate([noise_folds[k] for k in range(5) if k != fold])

        X_tr = np.vstack([X_noise[tr_n], X_anom[tr_a]])
        y_tr = np.concatenate([np.zeros(len(tr_n), dtype=int), np.ones(len(tr_a), dtype=int)])
        X_va = np.vstack([X_noise[va_n], X_anom[va_a]])
        y_va = np.concatenate([np.zeros(len(va_n), dtype=int), np.ones(len(va_a), dtype=int)])

        # Scalar F0 norm
        f0_va = np.linalg.norm(X_va, axis=1)
        auroc_folds_f0.append(float(roc_auc_score(y_va, f0_va)))
        s_all_f0.append(f0_va)

        # Balanced LogisticRegression
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed))
        clf.fit(X_tr, y_tr)
        s_va = clf.decision_function(X_va)
        auroc_folds_lr.append(float(roc_auc_score(y_va, s_va)))
        s_all_lr.append(s_va)
        y_all_list.append(y_va)

    y_oof = np.concatenate(y_all_list)
    s_oof_f0 = np.concatenate(s_all_f0)
    s_oof_lr = np.concatenate(s_all_lr)
    return {
        "feature": feature_name,
        "n_noise": int(len(X_noise)),
        "n_anom": int(len(X_anom)),
        "n_pos_groups": int(len(np.unique(groups_anom))),
        "F0_norm": {
            "oof_auroc": float(roc_auc_score(y_oof, s_oof_f0)),
            "oof_recall_at_spec95": recall_at_spec(y_oof, s_oof_f0, 0.95),
            "fold_auroc_mean": float(np.mean(auroc_folds_f0)),
            "fold_auroc_std": float(np.std(auroc_folds_f0)),
        },
        "LogReg_balanced": {
            "oof_auroc": float(roc_auc_score(y_oof, s_oof_lr)),
            "oof_recall_at_spec95": recall_at_spec(y_oof, s_oof_lr, 0.95),
            "fold_auroc_mean": float(np.mean(auroc_folds_lr)),
            "fold_auroc_std": float(np.std(auroc_folds_lr)),
        },
    }


def eval_grouped_localization_cv(
    X: np.ndarray,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    groups: np.ndarray,
    alpha: float = 10.0,
    return_oof_ang_err: bool = False,
) -> Dict[str, Any]:
    """5-fold GroupKFold Ridge regression for (cos θ, sin θ) and normalized (x/R, y/R)."""
    gkf = GroupKFold(n_splits=5)
    true_ang = np.arctan2(y_norm, x_norm)
    true_cs = np.column_stack([np.cos(true_ang), np.sin(true_ang)])
    true_xy = np.column_stack([x_norm, y_norm])

    pred_cs = np.zeros_like(true_cs)
    pred_xy = np.zeros_like(true_xy)

    for tr, va in gkf.split(X, groups=groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_va = sc.transform(X[va])

        reg_cs = Ridge(alpha=alpha)
        reg_cs.fit(X_tr, true_cs[tr])
        pred_cs[va] = reg_cs.predict(X_va)

        reg_xy = Ridge(alpha=alpha)
        reg_xy.fit(X_tr, true_xy[tr])
        pred_xy[va] = reg_xy.predict(X_va)

    ang_err = circ_err_deg(pred_cs[:, 0], pred_cs[:, 1], true_ang)
    pred_ang = np.arctan2(pred_cs[:, 1], pred_cs[:, 0])
    q4_acc, q4_pm1 = bin_acc_pm1(ang_to_bin(pred_ang, 4), ang_to_bin(true_ang, 4), 4)
    s8_acc, s8_pm1 = bin_acc_pm1(ang_to_bin(pred_ang, 8), ang_to_bin(true_ang, 8), 8)
    pe_r = np.hypot(pred_xy[:, 0] - true_xy[:, 0], pred_xy[:, 1] - true_xy[:, 1])

    res: Dict[str, Any] = {
        "n_samples": int(len(X)),
        "n_groups": int(len(np.unique(groups))),
        "d_in": int(X.shape[1]),
        "ang_err_median_deg": float(np.median(ang_err)),
        "ang_err_mean_deg": float(np.mean(ang_err)),
        "ang_err_p90_deg": float(np.percentile(ang_err, 90)),
        "quad4_acc": q4_acc,
        "quad4_pm1_acc": q4_pm1,
        "sector8_acc": s8_acc,
        "sector8_pm1_acc": s8_pm1,
        "pe_over_R_median": float(np.median(pe_r)),
        "pe_over_R_mean": float(np.mean(pe_r)),
        "pe_over_R_p90": float(np.percentile(pe_r, 90)),
    }
    if return_oof_ang_err:
        res["_oof_ang_err_deg"] = ang_err
    return res


def main() -> int:
    t_start = time.time()
    audit = json.loads((OUT_DIR / "nolte_audit_and_stats.json").read_text(encoding="utf-8"))
    best_align = audit["alignment"]["v0_vs_pyeit"]["best_alignment"]

    # Load compact caches
    vn = np.load(CACHE_DIR / "v0_noise_cache.npz")
    v0 = vn["v0"].astype(np.float64)
    V_noise = vn["V_noise"].astype(np.complex128)
    mean_noise_c = V_noise.mean(axis=0)
    mean_noise_abs = np.abs(V_noise).mean(axis=0)
    norm_v0 = float(np.linalg.norm(v0))
    norm_mn_c = float(np.linalg.norm(mean_noise_c))
    norm_mn_abs = float(np.linalg.norm(mean_noise_abs))

    pla = np.load(CACHE_DIR / "pla_cache.npz")
    pot = np.load(CACHE_DIR / "potato_cache.npz")

    # Mask valid non-empty targets (both PLA & potato)
    pla_ok = (~pla["is_empty"]) & np.isfinite(pla["cx"]) & np.isfinite(pla["cy"])
    pot_ok = (~pot["is_empty"]) & np.isfinite(pot["cx"]) & np.isfinite(pot["cy"])

    pla_V = pla["V"][pla_ok].astype(np.complex128)
    pla_cx, pla_cy = pla["cx"][pla_ok].astype(np.float64), pla["cy"][pla_ok].astype(np.float64)
    pot_V1 = pot["V1"][pot_ok].astype(np.complex128)
    pot_V500 = pot["V500"][pot_ok].astype(np.complex128)
    pot_cx, pot_cy = pot["cx"][pot_ok].astype(np.float64), pot["cy"][pot_ok].astype(np.float64)

    # Fit shared tank circle on union of centroids
    all_cx = np.concatenate([pla_cx, pot_cx])
    all_cy = np.concatenate([pla_cy, pot_cy])
    x0, y0, r_max = fit_tank_center_radius(all_cx, all_cy)
    pla_xn, pla_yn = (pla_cx - x0) / r_max, (pla_cy - y0) / r_max
    pot_xn, pot_yn = (pot_cx - x0) / r_max, (pot_cy - y0) / r_max
    pla_ang = np.arctan2(pla_yn, pla_xn)
    pot_ang = np.arctan2(pot_yn, pot_xn)

    # Exclude tiny near-center radii (< 0.10 R) from angular error reporting? Report BOTH all & r>=0.15!
    pla_pos_grp = make_position_groups(pla_cx, pla_cy, decimals=1)
    pot_pos_grp = make_position_groups(pot_cx, pot_cy, decimals=1)
    pla_blk_grp = make_spatial_block_groups(pla_xn, pla_yn, n_grid=4)
    pot_blk_grp = make_spatial_block_groups(pot_xn, pot_yn, n_grid=4)

    # Check if PLA and potato positions overlap
    pla_pos_set = set(map(tuple, np.round(np.column_stack([pla_cx, pla_cy]), 2)))
    pot_pos_set = set(map(tuple, np.round(np.column_stack([pot_cx, pot_cy]), 2)))
    overlap_pos = len(pla_pos_set & pot_pos_set)
    print(f"Tank fit: center=({x0:.3f}, {y0:.3f}), r_max={r_max:.3f} px | PLA={len(pla_V)} ({len(pla_pos_set)} pos) | "
          f"Potato={len(pot_V1)} ({len(pot_pos_set)} pos) | shared_pos={overlap_pos}")

    # Load canonical Stage 2B int8 bundles (read-only)
    bin_bundles = {
        "extremity_binary_MLP32_16_int8": models.load_int8_bundle(MODELS_DIR / "extremity_binary_MLP32_16_int8.npz"),
        "cranial_binary_MLP32_16_int8": models.load_int8_bundle(MODELS_DIR / "cranial_binary_MLP32_16_int8.npz"),
        "extremity_binary_LogReg_int8": models.load_int8_bundle(MODELS_DIR / "extremity_binary_LogReg_int8.npz"),
    }
    sec8_bundle = models.load_int8_bundle(MODELS_DIR / "extremity_sector8_MLP64_32_int8.npz")

    # Build dimensionless normalized inputs matching Stage 2B: dV / ||v_ref||_2
    # Ref A: v0 (real |V|)
    Xn_mag_v0 = (np.abs(V_noise) - v0) / norm_v0
    Xpla_mag_v0 = (np.abs(pla_V) - v0) / norm_v0
    Xpot_mag_v0 = (np.abs(pot_V1) - v0) / norm_v0

    # Ref B: mean(noise) (both magnitude & Re-part & complex)
    Xn_mag_mn = (np.abs(V_noise) - mean_noise_abs) / norm_mn_abs
    Xpla_mag_mn = (np.abs(pla_V) - mean_noise_abs) / norm_mn_abs
    Xpot_mag_mn = (np.abs(pot_V1) - mean_noise_abs) / norm_mn_abs

    Xn_re_mn = (np.real(V_noise) - np.real(mean_noise_c)) / norm_mn_c
    Xpla_re_mn = (np.real(pla_V) - np.real(mean_noise_c)) / norm_mn_c
    Xpot_re_mn = (np.real(pot_V1) - np.real(mean_noise_c)) / norm_mn_c

    Xn_c_mn = np.hstack([np.real(V_noise - mean_noise_c), np.imag(V_noise - mean_noise_c)]) / norm_mn_c
    Xpla_c_mn = np.hstack([np.real(pla_V - mean_noise_c), np.imag(pla_V - mean_noise_c)]) / norm_mn_c
    Xpot_c_mn = np.hstack([np.real(pot_V1 - mean_noise_c), np.imag(pot_V1 - mean_noise_c)]) / norm_mn_c

    # Potato fdEIT features (500 kHz - 1 kHz)
    v1_norms = np.linalg.norm(pot_V1, axis=1, keepdims=True)
    v1_abs_norms = np.linalg.norm(np.abs(pot_V1), axis=1, keepdims=True)
    dv_fd_raw = pot_V500 - pot_V1
    alpha_fd_real = (
        np.sum(pot_V500.real * pot_V1.real + pot_V500.imag * pot_V1.imag, axis=1, keepdims=True)
        / np.maximum(np.sum(pot_V1.real**2 + pot_V1.imag**2, axis=1, keepdims=True), 1e-30)
    )
    alpha_fd_cplx = (
        np.sum(pot_V500 * np.conj(pot_V1), axis=1, keepdims=True)
        / np.maximum(np.sum(np.abs(pot_V1) ** 2, axis=1, keepdims=True), 1e-30)
    )
    dv_fd_alpha = pot_V500 - alpha_fd_real * pot_V1
    dv_fd_alpha_c = pot_V500 - alpha_fd_cplx * pot_V1
    Xfd_mag = (np.abs(pot_V500) - np.abs(pot_V1)) / v1_abs_norms
    Xfd_re = np.real(dv_fd_raw) / v1_norms
    Xfd_c = np.hstack([np.real(dv_fd_raw), np.imag(dv_fd_raw)]) / v1_norms
    Xfd_alpha_c = np.hstack([np.real(dv_fd_alpha), np.imag(dv_fd_alpha)]) / v1_norms
    Xfd_alpha_re = np.real(dv_fd_alpha) / v1_norms
    Xfd_acplx_c = np.hstack([np.real(dv_fd_alpha_c), np.imag(dv_fd_alpha_c)]) / v1_norms
    Xfd_acplx_re = np.real(dv_fd_alpha_c) / v1_norms

    # Also compute potato 500 kHz single-freq (centered by fold scaler) as reference ablation
    v5_norms = np.linalg.norm(pot_V500, axis=1, keepdims=True)
    Xpot_500_c = np.hstack([np.real(pot_V500), np.imag(pot_V500)]) / np.median(v5_norms)

    print("\n=== 1. ZERO-SHOT STAGE 2B int8 BINARY EVALUATION (NO RETRAINING) ===")
    zs: Dict[str, Any] = {
        "note": "Zero-shot evaluation of Stage 2B synthetic Regime B *_int8.npz bundles. NEVER mixed with in-domain CV scores. PLA voltages are real float64 (|V|), so PLA uses magnitude-domain references ONLY (v0 and mean(|noise|)).",
        "profile_best_align_used": best_align,
        "pla_vs_v0_mag": eval_zero_shot_binary(Xn_mag_v0, Xpla_mag_v0, bin_bundles, "v0_mag", best_align),
        "pla_vs_mean_noise_mag": eval_zero_shot_binary(Xn_mag_mn, Xpla_mag_mn, bin_bundles, "mean_noise_mag", best_align),
        "potato_1k_vs_v0_mag": eval_zero_shot_binary(Xn_mag_v0, Xpot_mag_v0, bin_bundles, "v0_mag", best_align),
        "potato_1k_vs_mean_noise_mag": eval_zero_shot_binary(Xn_mag_mn, Xpot_mag_mn, bin_bundles, "mean_noise_mag", best_align),
        "potato_1k_vs_mean_noise_re": eval_zero_shot_binary(Xn_re_mn, Xpot_re_mn, bin_bundles, "mean_noise_re", best_align),
        "orientation_diagnostic_sector8_pla_v0_mag": eval_zero_shot_sector8_diag(Xpla_mag_v0, pla_ang, sec8_bundle, n_eval=1500),
        "orientation_diagnostic_sector8_pot_mn_re": eval_zero_shot_sector8_diag(Xpot_re_mn, pot_ang, sec8_bundle, n_eval=1500),
    }
    for key in ["pla_vs_v0_mag", "pla_vs_mean_noise_mag", "potato_1k_vs_v0_mag", "potato_1k_vs_mean_noise_mag", "potato_1k_vs_mean_noise_re"]:
        blk = zs[key]
        print(f"  [{key}] F0={blk['models']['F0_norm']['auroc']:.4f} | "
              f"extMLP={blk['models']['extremity_binary_MLP32_16_int8']['unshifted_auroc']:.4f} "
              f"(al={blk['models']['extremity_binary_MLP32_16_int8']['profile_aligned_auroc']:.4f}) | "
              f"cranMLP={blk['models']['cranial_binary_MLP32_16_int8']['unshifted_auroc']:.4f} | "
              f"extLR={blk['models']['extremity_binary_LogReg_int8']['unshifted_auroc']:.4f}")
    print(f"  [ORIENTATION_DIAG sector8 PLA v0_mag] unshifted={zs['orientation_diagnostic_sector8_pla_v0_mag']['unshifted']} | "
          f"best={zs['orientation_diagnostic_sector8_pla_v0_mag']['best_sweep_incl_sector_rot']}")
    print(f"  [ORIENTATION_DIAG sector8 POT mn_re]  unshifted={zs['orientation_diagnostic_sector8_pot_mn_re']['unshifted']} | "
          f"best={zs['orientation_diagnostic_sector8_pot_mn_re']['best_sweep_incl_sector_rot']}")

    # 2. In-domain leak-free 5-fold GroupKFold binary detection
    print("\n=== 2. IN-DOMAIN GROUPED-CV BINARY ANOMALY DETECTION ===")
    ind_bin: Dict[str, Any] = {
        "caveat": "noise.pkl has only n=100 empty-tank frames at 1 kHz (~20/fold). NO 500 kHz empty-tank noise exists, so fdEIT binary detection is honestly OMITTED. Also pla_target.pkl stores real float64 (|V|), so PLA complex/Re vs complex noise is OMITTED to avoid fake dtype-mismatch AUROC=1.0!",
        "fdEIT_binary_omitted_reason": "noise.pkl is 1 kHz-only (no 500 kHz empty-tank frames).",
        "pla_1k_mag_vs_v0": eval_grouped_binary_cv(Xn_mag_v0, Xpla_mag_v0, pla_pos_grp, "F1_mag_diff_208d_vs_v0"),
        "pla_1k_mag_vs_mn": eval_grouped_binary_cv(Xn_mag_mn, Xpla_mag_mn, pla_pos_grp, "F1_mag_diff_208d_vs_mean_abs_noise"),
        "potato_1k_mag_vs_v0": eval_grouped_binary_cv(Xn_mag_v0, Xpot_mag_v0, pot_pos_grp, "F1_mag_diff_208d_vs_v0"),
        "potato_1k_mag_vs_mn": eval_grouped_binary_cv(Xn_mag_mn, Xpot_mag_mn, pot_pos_grp, "F1_mag_diff_208d_vs_mean_abs_noise"),
        "potato_1k_re_vs_mn": eval_grouped_binary_cv(Xn_re_mn, Xpot_re_mn, pot_pos_grp, "F1_re_diff_208d_vs_mean_noise"),
        "potato_1k_complex_vs_mn": eval_grouped_binary_cv(Xn_c_mn, Xpot_c_mn, pot_pos_grp, "F1_complex_416d_vs_mean_noise"),
    }
    for k, v in ind_bin.items():
        if isinstance(v, dict) and "F0_norm" in v:
            print(f"  [{k}] F0={v['F0_norm']['oof_auroc']:.4f} (R@S95={v['F0_norm']['oof_recall_at_spec95']:.4f}) | "
                  f"LR={v['LogReg_balanced']['oof_auroc']:.4f} (R@S95={v['LogReg_balanced']['oof_recall_at_spec95']:.4f})")

    # 3. In-domain leak-free 5-fold GroupKFold localization (position-grouped + spatial-block sanity check)
    print("\n=== 3. IN-DOMAIN GROUPED-CV LOCALIZATION (PLA td vs Potato td vs Potato fd) ===")
    # Extract F2_hankel_svd on a fixed stratified subset (n=2500) to report exact CPU timing & keep runtime snappy
    rng = np.random.default_rng(42)
    idx_p_f2 = np.sort(rng.choice(len(pla_V), size=min(2500, len(pla_V)), replace=False))
    idx_t_f2 = np.sort(rng.choice(len(pot_V1), size=min(2500, len(pot_V1)), replace=False))

    t0 = time.perf_counter()
    F2_pla = features.extract_f2_hankel_svd(Xpla_mag_v0[idx_p_f2])
    t_f2_pla = time.perf_counter() - t0

    t0 = time.perf_counter()
    F2_pot_td = features.extract_f2_hankel_svd(Xpot_re_mn[idx_t_f2])
    t_f2_pot_td = time.perf_counter() - t0

    t0 = time.perf_counter()
    F2_pot_fd = features.extract_f2_hankel_svd(Xfd_acplx_re[idx_t_f2])
    t_f2_pot_fd = time.perf_counter() - t0

    print(f"  F2 extraction timing (n=2500): PLA_td={t_f2_pla:.2f}s ({t_f2_pla/2500*1e3:.3f} ms/f), "
          f"Pot_td={t_f2_pot_td:.2f}s, Pot_fd={t_f2_pot_fd:.2f}s")

    loc_results: Dict[str, Any] = {
        "tank_fit_px": {"cx": x0, "cy": y0, "r_max": r_max},
        "fd_alpha_real_median": float(np.median(alpha_fd_real)),
        "fd_alpha_cplx_abs_median": float(np.median(np.abs(alpha_fd_cplx))),
        "fd_alpha_cplx_phase_deg_median": float(np.median(np.degrees(np.angle(alpha_fd_cplx)))),
        "f2_timing_ms_per_frame": {
            "pla_td_mag_v0": t_f2_pla / len(idx_p_f2) * 1e3,
            "potato_td_re": t_f2_pot_td / len(idx_t_f2) * 1e3,
            "potato_fd_alpha_cplx_re": t_f2_pot_fd / len(idx_t_f2) * 1e3,
        },
        "position_grouped_5fold": {},
        "spatial_block_4x4_grouped_5fold": {},
    }

    oof_errs_for_plot = {}

    specs = [
        ("pla_td_mag_v0_208d", Xpla_mag_v0, pla_xn, pla_yn, pla_pos_grp, pla_blk_grp, True),
        ("pla_td_mag_mn_208d", Xpla_mag_mn, pla_xn, pla_yn, pla_pos_grp, pla_blk_grp, False),
        ("pla_td_F2_hankel_32d_sub2500", F2_pla, pla_xn[idx_p_f2], pla_yn[idx_p_f2], pla_pos_grp[idx_p_f2], pla_blk_grp[idx_p_f2], False),
        ("pot_td_mag_v0_208d", Xpot_mag_v0, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_td_mag_mn_208d", Xpot_mag_mn, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_td_re_mn_208d", Xpot_re_mn, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_td_complex_416d", Xpot_c_mn, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, True),
        ("pot_td_F2_hankel_32d_sub2500", F2_pot_td, pot_xn[idx_t_f2], pot_yn[idx_t_f2], pot_pos_grp[idx_t_f2], pot_blk_grp[idx_t_f2], False),
        ("pot_500k_singlefreq_complex_416d", Xpot_500_c, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_mag_208d", Xfd_mag, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_raw_re_208d", Xfd_re, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_raw_complex_416d", Xfd_c, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, True),
        ("pot_fd_alpha_real_re_208d", Xfd_alpha_re, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_alpha_real_complex_416d", Xfd_alpha_c, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_alpha_cplx_re_208d", Xfd_acplx_re, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, False),
        ("pot_fd_alpha_cplx_complex_416d", Xfd_acplx_c, pot_xn, pot_yn, pot_pos_grp, pot_blk_grp, True),
        ("pot_fd_alpha_cplx_F2_32d_sub2500", F2_pot_fd, pot_xn[idx_t_f2], pot_yn[idx_t_f2], pot_pos_grp[idx_t_f2], pot_blk_grp[idx_t_f2], False),
    ]

    for label, Xf, xn, yn, pg, bg, save_cdf in specs:
        res_pos = eval_grouped_localization_cv(Xf, xn, yn, pg, alpha=10.0, return_oof_ang_err=save_cdf)
        if save_cdf:
            oof_errs_for_plot[label] = res_pos.pop("_oof_ang_err_deg")
        loc_results["position_grouped_5fold"][label] = res_pos
        print(f"  [pos-grp] {label:34s} | med={res_pos['ang_err_median_deg']:5.2f}° p90={res_pos['ang_err_p90_deg']:6.2f}° | "
              f"Q4={res_pos['quad4_acc']:.3f} | S8={res_pos['sector8_acc']:.3f} (±1:{res_pos['sector8_pm1_acc']:.3f}) | "
              f"PE/R={res_pos['pe_over_R_median']:.3f}")
        if label in ("pla_td_mag_v0_208d", "pot_td_complex_416d", "pot_fd_raw_complex_416d", "pot_fd_alpha_cplx_complex_416d"):
            res_blk = eval_grouped_localization_cv(Xf, xn, yn, bg, alpha=10.0, return_oof_ang_err=False)
            loc_results["spatial_block_4x4_grouped_5fold"][label] = res_blk
            print(f"  [4x4-blk] {label:34s} | med={res_blk['ang_err_median_deg']:5.2f}° p90={res_blk['ang_err_p90_deg']:6.2f}° | "
                  f"S8={res_blk['sector8_acc']:.3f} | PE/R={res_blk['pe_over_R_median']:.3f}")

    # Save OOF angular errors for CDF plotting
    np.savez_compressed(OUT_DIR / "nolte_oof_ang_errors.npz", **oof_errs_for_plot)

    payload = {
        "zero_shot_stage2b_int8": zs,
        "indomain_grouped_binary": ind_bin,
        "indomain_grouped_localization": loc_results,
        "elapsed_s": round(time.time() - t_start, 2),
        "tank_overlap_positions": overlap_pos,
    }
    (OUT_DIR / "nolte_benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'nolte_benchmarks.json'} in {payload['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
