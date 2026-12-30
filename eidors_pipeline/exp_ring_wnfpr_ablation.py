#!/usr/bin/env python3
"""Root-cause diagnosis, candidate ablation, and full 10-pair re-validation for ring_g2a wnFPR Flags.

Read-only on `src/`, `configs/`, `*.npz`, and existing baseline JSONs.
Outputs structured JSON to `eidors_pipeline/demo_outputs/ring_wnfpr_ablation_summary.json`.

Scope tags:
  ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL, DESKTOP_CPU_TIMING_ONLY,
  SANDBOX_SINGLE_GEOMETRY, NON_CLINICAL_PHANTOM, MCU_NOT_YET_TESTED,
  SYNTHETIC_SENSITIVITY_CHECK.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.stats

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    SharedEquivCircCNN,
    _int8_sim_bin_logits,
    _roc_auc_binary,
    _sigmoid,
    audit_zero_and_white_noise_fpr,
    conformal_quantile,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    make_ring_tensor,
)
from src.dataset_schema import Gate0Dataset, load_gate0_dataset, split_disjoint_subjects
from src.multimode_pipeline import (
    apply_pperp_real,
    compute_calibrated_fd_features,
    compute_dataset_rho_perp_2d,
    fit_train_null_pperp,
    reorder_std_to_rel_if_needed,
)

DATA_DIR = REPO_ROOT / "eidors_pipeline" / "data" / "gate0_dual"
OUT_JSON = REPO_ROOT / "eidors_pipeline" / "demo_outputs" / "ring_wnfpr_ablation_summary.json"
POST_APPLY_JSON = (
    REPO_ROOT / "eidors_pipeline" / "demo_outputs" / "gate0_ring_b1_w15_post_apply_summary.json"
)
BASE_POST_FIX_JSON = REPO_ROOT / "eidors_pipeline" / "demo_outputs" / "gate0_post_fix_summary.json"

RING_SPECS: List[Tuple[str, str, str]] = [
    ("cranial_ring", "", "opp_unique_d8"),
    ("cranial_ring", "_skip5", "skip5_d6"),
    ("thorax_ring", "", "opp_unique_d8"),
    ("thorax_ring", "_skip5", "skip5_d6"),
    ("calf_ring", "", "opp_unique_d8"),
    ("calf_ring", "_skip5", "skip5_d6"),
    ("thigh_ring", "", "opp_unique_d8"),
    ("thigh_ring", "_skip5", "skip5_d6"),
    ("forearm_ring", "", "opp_unique_d8"),
    ("forearm_ring", "_skip5", "skip5_d6"),
]

SEEDS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
EPOCHS = 65
BATCH_SIZE = 32
LR = 4e-3
WN_N = 2000
WN_N_LOCKED = 5000
WN_CAL_N = 500
FPR_WARN = 0.10
P0_WARN = 0.50

TRAIN_RECIPES: Tuple[str, ...] = (
    "C0_baseline",
    "B1_clip_rho",
    "B1_w15",
    "W5a_b1_w15_pperp_r4",
    "W5b_b1_w15_pperp_r0",
    "W6_b1_w15_wn_aug",
)

# Threshold / gate policies evaluated on B1_w15 (strictly zero test-subject / eval-seed leakage)
CAL_POLICIES: Tuple[str, ...] = (
    "W0_val_q95",
    "W1_conf_a05",
    "W2a_conf_a03",
    "W2b_conf_a02",
    "W3a_wn_q95_max",
    "W3b_wn_q97_max",
    "W3c_wn_q95_only",
    "W4a_efloor_p05_w0",
    "W4b_efloor_p95_w0",
    "W4c_efloor_p05_w3a",
    "W4d_efloor_p05_w2a",
    "W4e_efloor_p05_w3b",
)


def _bal2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m0 = y_true == 0
    m1 = y_true == 1
    r0 = float(np.mean(y_pred[m0] == 0)) if np.any(m0) else 0.0
    r1 = float(np.mean(y_pred[m1] == 1)) if np.any(m1) else 0.0
    return 0.5 * (r0 + r1)


def _compute_xy(ds: Gate0Dataset) -> Tuple[np.ndarray, float, float, float]:
    pos_all = ds.label_bin == 1
    cx = 0.5 * (float(ds.extent_mm[0]) + float(ds.extent_mm[1]))
    cy = 0.5 * (float(ds.extent_mm[2]) + float(ds.extent_mm[3]))
    sc = 0.5 * max(
        float(ds.extent_mm[1] - ds.extent_mm[0]),
        float(ds.extent_mm[3] - ds.extent_mm[2]),
        1.0,
    )
    y_xy = np.zeros((ds.n_samples, 2), dtype=np.float64)
    y_xy[pos_all, 0] = np.clip((ds.lesion_xyz_r[pos_all, 0] - cx) / sc, -1.0, 1.0)
    y_xy[pos_all, 1] = np.clip((ds.lesion_xyz_r[pos_all, 1] - cy) / sc, -1.0, 1.0)
    return y_xy, cx, cy, sc


def _ring_norms(R: np.ndarray) -> np.ndarray:
    return np.linalg.norm(R.reshape(R.shape[0], -1), axis=1)


def _int8_sim_bin_logits_batch(
    model: SharedEquivCircCNN,
    X_raw: np.ndarray,
    qp: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Exact batched equivalent of `src.circ_cnn_shared._int8_sim_bin_logits`."""
    Xs = (np.asarray(X_raw, dtype=np.float64) * model.input_scale).astype(np.float32)
    B = Xs.shape[0]

    def _conv_q_b(
        x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> np.ndarray:
        Wq, sW, b = qe
        k, c_in, c_out = Wq.shape
        pad = k // 2
        xp = np.concatenate([x_f[:, -pad:, :], x_f, x_f[:, :pad, :]], axis=1) if pad > 0 else x_f
        cols = np.concatenate([xp[:, i : i + 16, :] for i in range(k)], axis=2)  # (B, 16, k*c_in)
        mx = np.max(np.abs(cols), axis=(1, 2), keepdims=True).astype(np.float64)
        s64 = np.where(mx > 0.0, mx / 127.0, 1.0)
        cq = np.clip(np.round(cols / s64), -127, 127).astype(np.int8)
        sA = s64.astype(np.float32)
        acc = cq.astype(np.int32) @ Wq.reshape(k * c_in, c_out).astype(np.int32)
        return np.maximum(acc.astype(np.float32) * (sA * sW[None, None, :]) + b[None, None, :], 0.0)

    def _lin_q_b(
        x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray], relu: bool
    ) -> np.ndarray:
        Wq, sW, b = qe
        mx = np.max(np.abs(x_f), axis=1, keepdims=True).astype(np.float64)
        s64 = np.where(mx > 0.0, mx / 127.0, 1.0)
        xq = np.clip(np.round(x_f / s64), -127, 127).astype(np.int8)
        sA = s64.astype(np.float32)
        acc = xq.astype(np.int32) @ Wq.astype(np.int32)
        y = acc.astype(np.float32) * (sA * sW[None, :]) + b[None, :]
        return np.maximum(y, 0.0) if relu else y

    a1 = _conv_q_b(Xs, qp["W1"])
    a2 = _conv_q_b(a1, qp["W2"])
    fp = np.concatenate([a2.mean(axis=1), a2.max(axis=1)], axis=1)
    ob = _lin_q_b(_lin_q_b(fp, qp["Wb1"], True), qp["Wb2"], False)[:, 0]
    return ob.astype(np.float64)


def _score_wn_i8(
    model: SharedEquivCircCNN,
    qp: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    X_wn: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    lg = _int8_sim_bin_logits_batch(model, X_wn, qp)
    return lg, _sigmoid(lg)


def _score_wn_fp64(model: SharedEquivCircCNN, X_wn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ex = (
        np.zeros((X_wn.shape[0], model.extra_2cls_dim), dtype=np.float64)
        if model.extra_2cls_dim > 0
        else None
    )
    outs, _ = model.forward_cache(X_wn * model.input_scale, X_extra=ex)
    lg = np.asarray(outs["bin"], dtype=np.float64)
    return lg, _sigmoid(lg)


def _eval_policy_metrics(
    p_te_pos: np.ndarray,
    p_te_neg: np.ndarray,
    norm_te_pos: np.ndarray,
    norm_te_neg: np.ndarray,
    p_wn_eval: np.ndarray,
    norm_wn_eval: np.ndarray,
    p_wn_uns: np.ndarray,
    norm_wn_uns: np.ndarray,
    p_zero: float,
    ex_nl_prob: Optional[float],
    ex_nl_norm: Optional[float],
    weak5_mask: np.ndarray,
    small5_mask: np.ndarray,
    th: float,
    efloor: float,
) -> Dict[str, Any]:
    pred_te_pos = (p_te_pos >= th) & (norm_te_pos >= efloor)
    pred_te_neg = (p_te_neg >= th) & (norm_te_neg >= efloor)
    pred_wn_ev = (p_wn_eval >= th) & (norm_wn_eval >= efloor)
    pred_wn_un = (p_wn_uns >= th) & (norm_wn_uns >= efloor)
    pred_zero = (p_zero >= th) & (0.0 >= efloor)

    wn_ev = float(np.mean(pred_wn_ev))
    wn_un = float(np.mean(pred_wn_un))
    rec = float(np.mean(pred_te_pos))
    spec = float(np.mean(~pred_te_neg))
    weak5_rej = float(np.mean(~pred_te_pos[weak5_mask])) if np.any(weak5_mask) else 0.0
    small5_rej = float(np.mean(~pred_te_pos[small5_mask])) if np.any(small5_mask) else 0.0
    ex_nl_det = (
        bool((ex_nl_prob >= th) and (ex_nl_norm >= efloor))
        if (ex_nl_prob is not None and ex_nl_norm is not None)
        else None
    )
    return {
        "th": float(th),
        "efloor": float(efloor),
        "recall": rec,
        "spec": spec,
        "fpr_te": float(1.0 - spec),
        "wn_fpr_eval": wn_ev,
        "wn_fpr_unseen": wn_un,
        "flagged_eval": bool((wn_ev > FPR_WARN) or (pred_zero and p_zero >= P0_WARN)),
        "flagged_unseen": bool((wn_un > FPR_WARN) or (pred_zero and p_zero >= P0_WARN)),
        "zero_rejected": bool(not pred_zero),
        "zero_flagged": bool(pred_zero and p_zero >= P0_WARN),
        "weak5_rej_rate": weak5_rej,
        "small5_rej_rate": small5_rej,
        "ex_nl_detected": ex_nl_det,
    }


def _fit_and_eval_one(
    ds: Gate0Dataset,
    nm: str,
    proto: str,
    recipe: str,
    tr_sids: Tuple[int, ...],
    va_sids: Tuple[int, ...],
    te_sids: Tuple[int, ...],
    seed: int,
    *,
    wn_n: int = WN_N,
    eval_seed_base: int = 9000,
    unseen_seed_base: int = 29000,
    cal_seed_base: int = 55000,
    include_stress: bool = False,
    include_fp_detail: bool = False,
    include_policies: bool = False,
) -> Dict[str, Any]:
    sp = split_disjoint_subjects(
        ds.subject_id,
        train_subjects=tr_sids,
        val_subjects=va_sids,
        test_subjects=te_sids,
    )
    m_tr, m_va, m_te = sp["train"], sp["val"], sp["test"]

    use_clip = recipe != "C0_baseline"
    use_rho = recipe != "C0_baseline"
    w_2cls = 0.6 if recipe in ("C0_baseline", "B1_clip_rho") else 1.5
    pperp_rank = 12
    if recipe == "W5a_b1_w15_pperp_r4":
        pperp_rank = 4
    elif recipe == "W5b_b1_w15_pperp_r0":
        pperp_rank = 0
    use_wn_aug = recipe == "W6_b1_w15_wn_aug"

    X_all = reorder_std_to_rel_if_needed(
        compute_calibrated_fd_features(ds, ci_clip_abs=1.2 if use_clip else None),
        protocol=proto,
        sensor_type="ring_g2a",
        input_rel_order=False,
    )
    if pperp_rank > 0:
        U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=pperp_rank)
        X_proj = apply_pperp_real(X_all, U_nuis)
    else:
        U_nuis = np.zeros((X_all.shape[1], 0), dtype=np.float64)
        X_proj = X_all.copy()
    R_all = make_ring_tensor(X_proj, protocol=proto, normalize_l2=False)

    y_xy, cx_ref, cy_ref, xy_scale = _compute_xy(ds)
    ex_tr = ex_va = ex_te = None
    extra_dim = 0
    if use_rho:
        rho = compute_dataset_rho_perp_2d(ds, clip_abs=1.2, rho_clip=5.0)
        pm = m_tr & (ds.label_bin == 1)
        mu = rho[pm].mean(axis=0, keepdims=True)
        sd = np.maximum(rho[pm].std(axis=0, keepdims=True), 1e-6)
        rs = (rho - mu) / sd
        ex_tr, ex_va, ex_te = rs[m_tr], rs[m_va], rs[m_te]
        extra_dim = 2

    # Training arrays (optional W6 isotropic white-noise null anchors, strictly train-only)
    R_fit = R_all[m_tr]
    yb_fit = ds.label_bin[m_tr]
    yc_fit = ds.label_2cls[m_tr]
    ys_fit = ds.sector8[m_tr]
    yxy_fit = y_xy[m_tr]
    ex_fit = ex_tr
    if use_wn_aug:
        tr_null_m = yb_fit == 0
        n_aug = max(1, int(round(0.20 * int(np.sum(tr_null_m)))))
        tr_std = float(np.std(R_fit[tr_null_m]))
        rng_aug = np.random.default_rng(seed + 77700 + te_sids[0])
        R_aug = rng_aug.normal(0.0, tr_std, size=(n_aug, 16, 24))
        R_fit = np.concatenate([R_fit, R_aug], axis=0)
        yb_fit = np.concatenate([yb_fit, np.zeros(n_aug, dtype=yb_fit.dtype)])
        yc_fit = np.concatenate([yc_fit, np.full(n_aug, -1, dtype=yc_fit.dtype)])
        ys_fit = np.concatenate([ys_fit, np.full(n_aug, -1, dtype=ys_fit.dtype)])
        yxy_fit = np.concatenate([yxy_fit, np.zeros((n_aug, 2), dtype=yxy_fit.dtype)], axis=0)
        if ex_fit is not None:
            ex_fit = np.concatenate([ex_fit, np.zeros((n_aug, extra_dim), dtype=ex_fit.dtype)], axis=0)

    model = SharedEquivCircCNN(
        C_in=int(R_all.shape[2]),
        hidden_ch=8,
        include_xy=True,
        extra_2cls_dim=extra_dim,
        seed=seed,
    )
    hist = model.fit(
        R_fit, yb_fit, yc_fit, ys_fit, yxy_fit,
        R_all[m_va], ds.label_bin[m_va], ds.label_2cls[m_va], ds.sector8[m_va], y_xy[m_va],
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, w_2cls=w_2cls, seed=seed,
        X_extra_tr=ex_fit, X_extra_va=ex_va,
    )
    best_ep = int(np.argmin([h["val_loss"] for h in hist])) + 1
    best_vl = float(min(h["val_loss"] for h in hist))

    qp = model.quantize_int8_sim()
    tr_i8 = model.forward_int8_sim(R_all[m_tr], qparams=qp, X_extra=ex_tr)
    va_i8 = model.forward_int8_sim(R_all[m_va], qparams=qp, X_extra=ex_va)
    te_i8 = model.forward_int8_sim(R_all[m_te], qparams=qp, X_extra=ex_te)
    te_fp = model.predict(R_all[m_te], X_extra=ex_te)

    tr_null = ds.label_bin[m_tr] == 0
    va_null = ds.label_bin[m_va] == 0
    te_null = ds.label_bin[m_te] == 0
    te_pos = ds.label_bin[m_te] == 1
    tr_pos = ds.label_bin[m_tr] == 1

    va_null_scores = va_i8["bin"][va_null]
    ths = fit_null_thresholds(va_null_scores, ds.subject_id[m_va][va_null], alpha=0.05)
    th_q95 = float(ths["val_th_95"])
    th_conf_a05 = float(ths["conformal_95"])
    th_conf_a03 = float(conformal_quantile(va_null_scores, alpha=0.03))
    th_conf_a02 = float(conformal_quantile(va_null_scores, alpha=0.02))

    # Deterministic disjoint seeds for calibration, primary eval, and unseen eval
    te_sid = int(te_sids[0])
    cal_seed = int(cal_seed_base + te_sid * 100 + seed)
    eval_seed = int(eval_seed_base + te_sid * 100 + seed)
    uns_seed = int(unseen_seed_base + te_sid * 100 + seed)

    n_std_r = max(float(np.std(R_all[m_va][va_null])), 1e-6)
    n_std_x = max(float(np.std(X_all[m_va][va_null])), 1e-6)

    # Zero input (exact raw tensor)
    X_zero = np.zeros((1, 16, model.C_in), dtype=np.float64)
    lg_zero_i8 = float(_int8_sim_bin_logits(model, X_zero, qp)[0])
    p_zero_i8 = float(_sigmoid(np.array([lg_zero_i8]))[0])
    lg_zero_fp = float(_score_wn_fp64(model, X_zero)[0][0])
    p_zero_fp = float(_sigmoid(np.array([lg_zero_fp]))[0])

    # White-noise draws: calibration (disjoint!), primary eval, unseen eval, and P_perp-matched
    X_wn_cal = np.random.default_rng(cal_seed).normal(0.0, n_std_r, size=(WN_CAL_N, 16, 24))
    _, p_wn_cal = _score_wn_i8(model, qp, X_wn_cal)
    th_wn_cal_q95 = float(np.quantile(p_wn_cal, 0.95))
    th_wn_cal_q97 = float(np.quantile(p_wn_cal, 0.97))

    X_wn_ev = np.random.default_rng(eval_seed).normal(0.0, n_std_r, size=(wn_n, 16, 24))
    lg_wn_ev_i8, p_wn_ev_i8 = _score_wn_i8(model, qp, X_wn_ev)
    lg_wn_ev_fp, p_wn_ev_fp = _score_wn_fp64(model, X_wn_ev)

    X_wn_un = np.random.default_rng(uns_seed).normal(0.0, n_std_r, size=(wn_n, 16, 24))
    lg_wn_un_i8, p_wn_un_i8 = _score_wn_i8(model, qp, X_wn_un)

    # Physics-matched WN (generated in X_all space -> P_perp -> make_ring_tensor)
    X_wn_rawx = np.random.default_rng(eval_seed).normal(0.0, n_std_x, size=(wn_n, X_all.shape[1]))
    X_wn_pp_in = make_ring_tensor(
        apply_pperp_real(X_wn_rawx, U_nuis) if pperp_rank > 0 else X_wn_rawx,
        protocol=proto,
        normalize_l2=False,
    )
    _, p_wn_pp = _score_wn_i8(model, qp, X_wn_pp_in)

    # Norms for energy_floor & diagnostics
    norm_tr_n = _ring_norms(R_all[m_tr][tr_null])
    norm_va_n = _ring_norms(R_all[m_va][va_null])
    norm_te_n = _ring_norms(R_all[m_te][te_null])
    norm_te_p = _ring_norms(R_all[m_te][te_pos])
    norm_wn_ev = _ring_norms(X_wn_ev)
    norm_wn_un = _ring_norms(X_wn_un)

    efloor_p05 = float(np.quantile(norm_tr_n, 0.05))
    efloor_p95_va = float(np.quantile(norm_va_n, 0.95))

    # Real lesion metrics (2-class, S8, PE, AUROC, gap)
    te_yb = ds.label_bin[m_te]
    auroc_i8 = float(_roc_auc_binary(te_yb, te_i8["bin"]))
    auroc_fp = float(_roc_auc_binary(te_yb, te_fp["bin"]))
    y2_te = ds.label_2cls[m_te][te_pos]
    p2_i8 = te_i8["2cls"][te_pos]
    p2_fp = te_fp["2cls"][te_pos]
    bal2_i8 = _bal2(y2_te, (p2_i8 >= 0.5).astype(np.int64))
    bal2_fp = _bal2(y2_te, (p2_fp >= 0.5).astype(np.int64))
    auc2_i8 = float(_roc_auc_binary(y2_te, p2_i8))
    tr_bal2_i8 = _bal2(
        ds.label_2cls[m_tr][tr_pos],
        (tr_i8["2cls"][tr_pos] >= 0.5).astype(np.int64),
    )

    p_s8 = np.argmax(te_i8["s8"], axis=1)
    t_s8 = ds.sector8[m_te]
    s8_acc = float(np.mean(p_s8[te_pos] == t_s8[te_pos]))
    d_sec = np.minimum((p_s8[te_pos] - t_s8[te_pos]) % 8, (t_s8[te_pos] - p_s8[te_pos]) % 8)
    s8_pm1 = float(np.mean(d_sec <= 1))
    pred_xy_mm = te_i8["xy"] * xy_scale + np.array([cx_ref, cy_ref])
    pe_med = float(
        np.median(np.linalg.norm(pred_xy_mm[te_pos] - ds.lesion_xyz_r[m_te][te_pos, :2], axis=1))
    )

    # Weakest 5% norm & smallest 5% radius positive test lesions
    radii_te_p = ds.lesion_xyz_r[m_te][te_pos, 3]
    weak5_mask = norm_te_p <= float(np.quantile(norm_te_p, 0.05))
    small5_mask = radii_te_p <= float(np.quantile(radii_te_p, 0.05))
    ex_nl_prob = float(te_i8["bin"][te_pos][0]) if te_sid == 4 else None
    ex_nl_norm = float(norm_te_p[0]) if te_sid == 4 else None

    # Base W0 metrics
    wn_ev_fpr = float(np.mean(p_wn_ev_i8 >= th_q95))
    wn_ev_fpr_fp = float(np.mean(p_wn_ev_fp >= th_q95))
    wn_un_fpr = float(np.mean(p_wn_un_i8 >= th_q95))
    wn_pp_fpr = float(np.mean(p_wn_pp >= th_q95))
    fpr_tr = float(np.mean(tr_i8["bin"][tr_null] >= th_q95))
    fpr_va = float(np.mean(va_null_scores >= th_q95))
    fpr_te = float(np.mean(te_i8["bin"][te_null] >= th_q95))
    rec_q95 = float(np.mean(te_i8["bin"][te_pos] >= th_q95))
    spec_q95 = float(1.0 - fpr_te)

    # U_nuis energy capture ratio (null energy projected onto U_nuis)
    if pperp_rank > 0:
        proj_e_tr = float(
            np.mean(
                np.linalg.norm(X_all[m_tr][tr_null] @ U_nuis, axis=1)
                / np.maximum(np.linalg.norm(X_all[m_tr][tr_null], axis=1), 1e-30)
            )
        )
        proj_e_va = float(
            np.mean(
                np.linalg.norm(X_all[m_va][va_null] @ U_nuis, axis=1)
                / np.maximum(np.linalg.norm(X_all[m_va][va_null], axis=1), 1e-30)
            )
        )
        proj_e_te = float(
            np.mean(
                np.linalg.norm(X_all[m_te][te_null] @ U_nuis, axis=1)
                / np.maximum(np.linalg.norm(X_all[m_te][te_null], axis=1), 1e-30)
            )
        )
    else:
        proj_e_tr = proj_e_va = proj_e_te = 0.0

    # Baseline parity check on locked seed=42
    base_metrics: Dict[str, Any] = {
        "pair": nm,
        "protocol": proto,
        "recipe": recipe,
        "te_sid": te_sid,
        "va_sid": int(va_sids[0]),
        "seed": int(seed),
        "pperp_rank": int(U_nuis.shape[1]),
        "best_ep": best_ep,
        "best_val_loss": best_vl,
        "th_q95": th_q95,
        "th_conf_a05": th_conf_a05,
        "th_conf_a03": th_conf_a03,
        "th_conf_a02": th_conf_a02,
        "th_wn_cal_q95": th_wn_cal_q95,
        "th_wn_cal_q97": th_wn_cal_q97,
        "noise_std_r": n_std_r,
        "efloor_p05": efloor_p05,
        "efloor_p95_va": efloor_p95_va,
        "auroc_i8": auroc_i8,
        "auroc_fp64": auroc_fp,
        "recall_q95": rec_q95,
        "spec_q95": spec_q95,
        "fpr_tr": fpr_tr,
        "fpr_va": fpr_va,
        "fpr_te": fpr_te,
        "wn_fpr_eval_i8": wn_ev_fpr,
        "wn_fpr_eval_fp64": wn_ev_fpr_fp,
        "wn_fpr_pp_i8": wn_pp_fpr,
        "wn_fpr_unseen_i8": wn_un_fpr,
        "flagged_eval": bool((wn_ev_fpr > FPR_WARN) or (p_zero_i8 >= P0_WARN)),
        "flagged_unseen": bool((wn_un_fpr > FPR_WARN) or (p_zero_i8 >= P0_WARN)),
        "logit_zero_i8": lg_zero_i8,
        "prob_zero_i8": p_zero_i8,
        "prob_zero_fp64": p_zero_fp,
        "bal2_i8": bal2_i8,
        "bal2_fp64": bal2_fp,
        "tr_bal2_i8": tr_bal2_i8,
        "gap_tr_te_bal2": float(tr_bal2_i8 - bal2_i8),
        "auc2_i8": auc2_i8,
        "s8_acc": s8_acc,
        "s8_pm1": s8_pm1,
        "pe_median_mm": pe_med,
        "max_i8_fp64_bin_wn": float(np.max(np.abs(p_wn_ev_i8 - p_wn_ev_fp))),
        "mean_i8_fp64_bin_wn": float(np.mean(np.abs(p_wn_ev_i8 - p_wn_ev_fp))),
        "max_i8_fp64_bin_te": float(np.max(np.abs(te_i8["bin"] - te_fp["bin"]))),
        "max_i8_fp64_2cls": float(np.max(np.abs(p2_i8 - p2_fp))),
        "mean_i8_fp64_2cls": float(np.mean(np.abs(p2_i8 - p2_fp))),
        "proj_e_tr": proj_e_tr,
        "proj_e_va": proj_e_va,
        "proj_e_te": proj_e_te,
        "norm_tr_x_mean": float(np.mean(np.linalg.norm(X_proj[m_tr][tr_null], axis=1))),
        "norm_va_x_mean": float(np.mean(np.linalg.norm(X_proj[m_va][va_null], axis=1))),
        "norm_te_x_mean": float(np.mean(np.linalg.norm(X_proj[m_te][te_null], axis=1))),
        "norm_va_r_mean": float(np.mean(norm_va_n)),
        "norm_wn_ev_mean": float(np.mean(norm_wn_ev)),
        "min_lesion_norm_ratio_va": float(np.min(norm_te_p) / max(float(np.mean(norm_va_n)), 1e-30)),
        "p05_lesion_norm_ratio_va": float(np.quantile(norm_te_p, 0.05) / max(float(np.mean(norm_va_n)), 1e-30)),
        "wn_ev_p50": float(np.quantile(p_wn_ev_i8, 0.50)),
        "wn_ev_p95": float(np.quantile(p_wn_ev_i8, 0.95)),
        "va_null_p95": th_q95,
        "te_null_p95": float(np.quantile(te_i8["bin"][te_null], 0.95)),
        "weak5_rej_q95": float(np.mean(te_i8["bin"][te_pos][weak5_mask] < th_q95)) if np.any(weak5_mask) else 0.0,
        "small5_rej_q95": float(np.mean(te_i8["bin"][te_pos][small5_mask] < th_q95)) if np.any(small5_mask) else 0.0,
        "ex_nl_prob": ex_nl_prob,
    }

    if include_policies:
        p_te_pos = te_i8["bin"][te_pos]
        p_te_neg = te_i8["bin"][te_null]
        policy_defs = {
            "W0_val_q95": (th_q95, 0.0),
            "W1_conf_a05": (th_conf_a05, 0.0),
            "W2a_conf_a03": (th_conf_a03, 0.0),
            "W2b_conf_a02": (th_conf_a02, 0.0),
            "W3a_wn_q95_max": (max(th_conf_a05, th_wn_cal_q95), 0.0),
            "W3b_wn_q97_max": (max(th_conf_a05, th_wn_cal_q97), 0.0),
            "W3c_wn_q95_only": (th_wn_cal_q95, 0.0),
            "W4a_efloor_p05_w0": (th_q95, efloor_p05),
            "W4b_efloor_p95_w0": (th_q95, efloor_p95_va),
            "W4c_efloor_p05_w3a": (max(th_conf_a05, th_wn_cal_q95), efloor_p05),
            "W4d_efloor_p05_w2a": (th_conf_a03, efloor_p05),
            "W4e_efloor_p05_w3b": (max(th_conf_a05, th_wn_cal_q97), efloor_p05),
        }
        base_metrics["policies"] = {
            pol: _eval_policy_metrics(
                p_te_pos, p_te_neg, norm_te_p, norm_te_n,
                p_wn_ev_i8, norm_wn_ev, p_wn_un_i8, norm_wn_un,
                p_zero_i8, ex_nl_prob, ex_nl_norm,
                weak5_mask, small5_mask, th_p, ef_p,
            )
            for pol, (th_p, ef_p) in policy_defs.items()
        }

    if include_fp_detail:
        fp_m = p_wn_ev_i8 >= th_q95
        tn_m = ~fp_m
        wn_flat = X_wn_ev.reshape(wn_n, -1)
        wn_max = np.max(np.abs(wn_flat), axis=1)
        pos_mean = R_all[m_tr][tr_pos].mean(axis=0).reshape(-1)
        pos_u = pos_mean / max(float(np.linalg.norm(pos_mean)), 1e-30)
        cos_pos = (wn_flat @ pos_u) / np.maximum(norm_wn_ev, 1e-30)
        null_mean = R_all[m_tr][tr_null].mean(axis=0).reshape(-1)
        null_u = null_mean / max(float(np.linalg.norm(null_mean)), 1e-30)
        cos_null = (wn_flat @ null_u) / np.maximum(norm_wn_ev, 1e-30)
        base_metrics["fp_detail"] = {
            "n_fp": int(np.sum(fp_m)),
            "n_tn": int(np.sum(tn_m)),
            "corr_logit_norm": float(np.corrcoef(norm_wn_ev, lg_wn_ev_i8)[0, 1]),
            "corr_logit_maxabs": float(np.corrcoef(wn_max, lg_wn_ev_i8)[0, 1]),
            "corr_logit_cos_pos": float(np.corrcoef(cos_pos, lg_wn_ev_i8)[0, 1]),
            "fp_norm_mean": float(np.mean(norm_wn_ev[fp_m])) if np.any(fp_m) else None,
            "tn_norm_mean": float(np.mean(norm_wn_ev[tn_m])) if np.any(tn_m) else None,
            "fp_maxabs_mean": float(np.mean(wn_max[fp_m])) if np.any(fp_m) else None,
            "tn_maxabs_mean": float(np.mean(wn_max[tn_m])) if np.any(tn_m) else None,
            "fp_cos_pos_mean": float(np.mean(cos_pos[fp_m])) if np.any(fp_m) else None,
            "tn_cos_pos_mean": float(np.mean(cos_pos[tn_m])) if np.any(tn_m) else None,
            "fp_cos_null_mean": float(np.mean(cos_null[fp_m])) if np.any(fp_m) else None,
            "tn_cos_null_mean": float(np.mean(cos_null[tn_m])) if np.any(tn_m) else None,
            "fp_logit_med": float(np.median(lg_wn_ev_i8[fp_m])) if np.any(fp_m) else None,
            "tn_logit_med": float(np.median(lg_wn_ev_i8[tn_m])) if np.any(tn_m) else None,
            "zero_logit": lg_zero_i8,
            "val_null_norm_mean": float(np.mean(norm_va_n)),
            "te_null_norm_mean": float(np.mean(norm_te_n)),
            "weak5_lesion_norm_mean": float(np.mean(norm_te_p[weak5_mask])),
            "weak5_lesion_prob_min": float(np.min(te_i8["bin"][te_pos][weak5_mask])),
            "weak5_lesion_prob_med": float(np.median(te_i8["bin"][te_pos][weak5_mask])),
            "all_lesion_norm_med": float(np.median(norm_te_p)),
            "all_lesion_prob_p05": float(np.quantile(te_i8["bin"][te_pos], 0.05)),
        }

    if include_stress:
        pol_subset = {
            "W0_val_q95": (th_q95, 0.0),
            "W1_conf_a05": (th_conf_a05, 0.0),
            "W2a_conf_a03": (th_conf_a03, 0.0),
            "W3a_wn_q95_max": (max(th_conf_a05, th_wn_cal_q95), 0.0),
            "W3b_wn_q97_max": (max(th_conf_a05, th_wn_cal_q97), 0.0),
            "W4c_efloor_p05_w3a": (max(th_conf_a05, th_wn_cal_q95), efloor_p05),
            "W4e_efloor_p05_w3b": (max(th_conf_a05, th_wn_cal_q97), efloor_p05),
        }
        stress: Dict[str, Any] = {}
        scales = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
        for mult in scales:
            if mult == 0.0:
                X_s = np.zeros((1, 16, 24), dtype=np.float64)
            else:
                rng_s = np.random.default_rng(eval_seed + int(mult * 1000) + 31)
                X_s = rng_s.normal(0.0, n_std_r * mult, size=(2000, 16, 24))
            _, p_s = _score_wn_i8(model, qp, X_s)
            nm_s = _ring_norms(X_s)
            stress[f"wn_{mult:.2f}x"] = {
                pn: float(np.mean((p_s >= th_p) & (nm_s >= ef_p)))
                for pn, (th_p, ef_p) in pol_subset.items()
            }
        # Single-channel spike proxy (1 random channel replaced by +/- 5x or 10x noise_std)
        for sp_mult in (5.0, 10.0):
            rng_sp = np.random.default_rng(eval_seed + int(sp_mult * 100) + 89)
            X_sp = rng_sp.normal(0.0, n_std_r, size=(2000, 16, 24))
            ii = np.arange(2000)
            rr = rng_sp.integers(0, 16, size=2000)
            cc = rng_sp.integers(0, 24, size=2000)
            sgn = rng_sp.choice(np.array([-1.0, 1.0]), size=2000)
            X_sp[ii, rr, cc] = sgn * sp_mult * n_std_r
            _, p_sp = _score_wn_i8(model, qp, X_sp)
            nm_sp = _ring_norms(X_sp)
            stress[f"spike_1ch_{int(sp_mult)}x"] = {
                pn: float(np.mean((p_sp >= th_p) & (nm_sp >= ef_p)))
                for pn, (th_p, ef_p) in pol_subset.items()
            }
        base_metrics["stress"] = stress

    return base_metrics


def _cv_task(task: Tuple[str, str, str, str, int, int, bool]) -> Dict[str, Any]:
    nm, suf, proto, recipe, fold, seed, inc_pol = task
    ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}{suf}.npz")
    te_sid = fold
    va_sid = (fold + 1) % 5
    tr_sids = tuple(s for s in range(5) if s not in (te_sid, va_sid))
    return _fit_and_eval_one(
        ds, nm, proto, recipe, tr_sids, (va_sid,), (te_sid,), seed=seed,
        wn_n=WN_N, include_policies=inc_pol,
    )


def _agg_recipe(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    arr = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    return {
        "n_fits": len(rows),
        "wn_fpr_eval_mean": float(arr("wn_fpr_eval_i8").mean()),
        "wn_fpr_eval_std": float(arr("wn_fpr_eval_i8").std()),
        "wn_fpr_eval_min": float(arr("wn_fpr_eval_i8").min()),
        "wn_fpr_eval_max": float(arr("wn_fpr_eval_i8").max()),
        "wn_fpr_eval_fp64_mean": float(arr("wn_fpr_eval_fp64").mean()),
        "wn_fpr_pp_mean": float(arr("wn_fpr_pp_i8").mean()),
        "wn_fpr_unseen_mean": float(arr("wn_fpr_unseen_i8").mean()),
        "wn_fpr_unseen_max": float(arr("wn_fpr_unseen_i8").max()),
        "n_flagged_eval": int(sum(bool(r["flagged_eval"]) for r in rows)),
        "n_flagged_unseen": int(sum(bool(r["flagged_unseen"]) for r in rows)),
        "fpr_te_mean": float(arr("fpr_te").mean()),
        "fpr_va_mean": float(arr("fpr_va").mean()),
        "fpr_tr_mean": float(arr("fpr_tr").mean()),
        "spec_mean": float(arr("spec_q95").mean()),
        "recall_mean": float(arr("recall_q95").mean()),
        "auroc_mean": float(arr("auroc_i8").mean()),
        "bal2_mean": float(arr("bal2_i8").mean()),
        "bal2_std": float(arr("bal2_i8").std()),
        "bal2_min": float(arr("bal2_i8").min()),
        "auc2_mean": float(arr("auc2_i8").mean()),
        "s8_mean": float(arr("s8_acc").mean()),
        "s8_pm1_mean": float(arr("s8_pm1").mean()),
        "pe_mm_mean": float(arr("pe_median_mm").mean()),
        "gap_tr_te_bal2_mean": float(arr("gap_tr_te_bal2").mean()),
        "prob_zero_max": float(arr("prob_zero_i8").max()),
        "prob_zero_mean": float(arr("prob_zero_i8").mean()),
        "proj_e_tr_mean": float(arr("proj_e_tr").mean()),
        "proj_e_va_mean": float(arr("proj_e_va").mean()),
        "proj_e_te_mean": float(arr("proj_e_te").mean()),
        "max_i8_fp64_bin_wn": float(arr("max_i8_fp64_bin_wn").max()),
        "mean_i8_fp64_bin_wn": float(arr("mean_i8_fp64_bin_wn").mean()),
        "max_i8_fp64_2cls": float(arr("max_i8_fp64_2cls").max()),
        "weak5_rej_mean": float(arr("weak5_rej_q95").mean()),
        "small5_rej_mean": float(arr("small5_rej_q95").mean()),
        "best_ep_mean": float(arr("best_ep").mean()),
    }


def _agg_policy(rows: List[Dict[str, Any]], pol: str) -> Dict[str, Any]:
    ps = [r["policies"][pol] for r in rows]
    arr = lambda k: np.array([p[k] for p in ps], dtype=np.float64)
    return {
        "n_fits": len(ps),
        "wn_ev_mean": float(arr("wn_fpr_eval").mean()),
        "wn_ev_std": float(arr("wn_fpr_eval").std()),
        "wn_ev_min": float(arr("wn_fpr_eval").min()),
        "wn_ev_max": float(arr("wn_fpr_eval").max()),
        "wn_un_mean": float(arr("wn_fpr_unseen").mean()),
        "wn_un_std": float(arr("wn_fpr_unseen").std()),
        "wn_un_max": float(arr("wn_fpr_unseen").max()),
        "n_flagged_ev": int(sum(bool(p["flagged_eval"]) for p in ps)),
        "n_flagged_un": int(sum(bool(p["flagged_unseen"]) for p in ps)),
        "spec_mean": float(arr("spec").mean()),
        "spec_std": float(arr("spec").std()),
        "spec_min": float(arr("spec").min()),
        "recall_mean": float(arr("recall").mean()),
        "recall_std": float(arr("recall").std()),
        "recall_min": float(arr("recall").min()),
        "weak5_rej_mean": float(arr("weak5_rej_rate").mean()),
        "weak5_rej_max": float(arr("weak5_rej_rate").max()),
        "small5_rej_mean": float(arr("small5_rej_rate").mean()),
        "zero_rej_rate": float(np.mean([bool(p["zero_rejected"]) for p in ps])),
        "zero_flag_count": int(sum(bool(p["zero_flagged"]) for p in ps)),
    }


def _verify_equivariance_and_footprint() -> Dict[str, Any]:
    rng = np.random.default_rng(123)
    m = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=42)
    X = rng.normal(size=(4, 16, 24))
    Xe = rng.normal(size=(4, 2))
    out0 = m.predict(X, X_extra=Xe)
    X_r1 = np.roll(X, shift=1, axis=1)
    out1 = m.predict(X_r1, X_extra=Xe)
    X_r2 = np.roll(X, shift=2, axis=1)
    out2 = m.predict(X_r2, X_extra=Xe)
    ang = 2.0 * np.pi / 16.0
    R1 = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    xy_rot = out0["xy"] @ R1.T
    # Norm-based energy_floor gate is strictly shift-invariant
    efloor_diff = float(np.max(np.abs(_ring_norms(X) - _ring_norms(X_r1))))
    fp = m.estimate_int8_bytes_and_macs()
    return {
        "bin_shift1_max_diff": float(np.max(np.abs(out0["bin"] - out1["bin"]))),
        "cls2_shift1_max_diff": float(np.max(np.abs(out0["2cls"] - out1["2cls"]))),
        "s8_shift2_max_diff": float(np.max(np.abs(np.roll(out0["s8"], 1, axis=1) - out2["s8"]))),
        "xy_shift1_max_diff": float(np.max(np.abs(xy_rot - out1["xy"]))),
        "energy_floor_l2_shift1_max_diff": efloor_diff,
        "footprint_b1_w15": {
            "weights_bytes_est": int(fp["est_int8_bytes_4head"]),
            "extra_scaler_bytes_fp32": 16,
            "total_bytes_est": int(fp["est_int8_bytes_4head"] + 16),
            "macs_4head_worst": int(fp["macs_4head_worst"]),
            "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
            "eval_scope": SIMULATED_INT8_EVAL_TAG,
            "calibration_policy_extra_bytes": 0,
            "calibration_policy_extra_macs": 0,
            "efloor_gate_extra_bytes_est": 4,
            "efloor_gate_extra_ops_per_frame": 384,
            "note": "W1/W2a/W2b/W3a/W3b add 0 bytes & 0 MACs at runtime; W4a/W4c/W4e add 1 fp32 threshold (4 B) + L2 norm check.",
        },
    }


def _beta_theory(n_null: int = 64, alpha_warn: float = 0.10) -> Dict[str, Any]:
    # Order stat X_(k) from n i.i.d. continuous RVs -> P(X_new >= X_(k)) ~ Beta(n + 1 - k, k)
    out = {}
    # np.quantile(..., 0.95) for n=64: virtual index 0.95*(63)=59.85 -> 1-indexed k = 60.85 -> a = 4.15, b = 60.85
    for name, a, b in [
        ("np_quantile_95_n64", 65.0 - 60.85, 60.85),
        ("conformal_a05_k62_n64", 65.0 - 62.0, 62.0),
        ("conformal_a03_k63_n64", 65.0 - 63.0, 63.0),
        ("conformal_a02_k64_n64", 65.0 - 64.0, 64.0),
    ]:
        mean_fpr = a / (a + b)
        sd_fpr = math.sqrt((a * b) / (((a + b) ** 2) * (a + b + 1.0)))
        p_gt_10 = float(1.0 - scipy.stats.beta.cdf(alpha_warn, a, b))
        p_gt_10_n2k = None
        out[name] = {
            "beta_a": round(a, 2),
            "beta_b": round(b, 2),
            "mean_fpr": round(mean_fpr, 5),
            "sd_fpr": round(sd_fpr, 5),
            "p_true_fpr_gt_10pct": round(p_gt_10, 5),
        }
    return {
        "n_va_null": n_null,
        "binomial_se_at_p05_n100": round(math.sqrt(0.05 * 0.95 / 100.0), 5),
        "binomial_se_at_p05_n2000": round(math.sqrt(0.05 * 0.95 / 2000.0), 5),
        "binomial_se_at_p08_n2000": round(math.sqrt(0.08 * 0.92 / 2000.0), 5),
        "beta_exceedance_models": out,
    }


def main() -> None:
    t0 = time.perf_counter()
    max_workers = min(6, max(1, (os.cpu_count() or 2) - 1))
    # Verify exact parity between batched int8_sim binary logits and src._int8_sim_bin_logits
    _m_chk = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=7)
    _qp_chk = _m_chk.quantize_int8_sim()
    _x_chk = np.random.default_rng(7).normal(0.0, 0.02, size=(64, 16, 24))
    _d_batch = float(
        np.max(np.abs(_int8_sim_bin_logits_batch(_m_chk, _x_chk, _qp_chk) - _int8_sim_bin_logits(_m_chk, _x_chk, _qp_chk)))
    )
    if _d_batch > 1e-5:
        raise RuntimeError(f"Batched int8_sim logit mismatch: {_d_batch}")
    print(
        f"Running ring_g2a wnFPR ablation & re-validation (max_workers={max_workers}, batch_i8_diff={_d_batch:.2e})...",
        flush=True,
    )

    # 1. Exact locked sid=4, seed=42 run for B1_w15 (with full FP draw details + stress matrix + parity)
    post_apply = json.loads(POST_APPLY_JSON.read_text(encoding="utf-8"))
    pa_map = {(r["pair"], r["protocol"]): r for r in post_apply["results"]}
    locked_b1_w15: Dict[str, Any] = {}
    locked_c0: Dict[str, Any] = {}
    parity_max_diff = 0.0
    t_lock0 = time.perf_counter()
    for nm, suf, proto in RING_SPECS:
        ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}{suf}.npz")
        key = f"{nm}|{proto}"
        r_b1 = _fit_and_eval_one(
            ds, nm, proto, "B1_w15", (0, 1, 2), (3,), (4,), seed=42,
            wn_n=WN_N_LOCKED, include_stress=True, include_fp_detail=True, include_policies=True,
        )
        r_c0 = _fit_and_eval_one(
            ds, nm, proto, "C0_baseline", (0, 1, 2), (3,), (4,), seed=42,
            wn_n=WN_N_LOCKED, include_policies=False,
        )
        locked_b1_w15[key] = r_b1
        locked_c0[key] = r_c0
        pa = pa_map[(nm, proto)]
        parity_max_diff = max(
            parity_max_diff,
            abs(round(r_b1["bal2_i8"], 4) - pa["bal2_i8"]),
            abs(round(r_b1["auroc_i8"], 4) - pa["auroc_i8"]),
            abs(round(r_b1["spec_q95"], 4) - pa["spec_cal"]),
            abs(round(r_b1["recall_q95"], 4) - pa["recall_cal"]),
        )
    locked_wall_s = time.perf_counter() - t_lock0
    print(f"Locked sid=4 done in {locked_wall_s:.1f}s | parity_max_diff={parity_max_diff:.6f}", flush=True)

    # 2. Full 150-fit LOOSV across all 6 training recipes (900 fits total)
    tasks: List[Tuple[str, str, str, str, int, int, bool]] = []
    for recipe in TRAIN_RECIPES:
        inc_pol = recipe == "B1_w15"
        for nm, suf, proto in RING_SPECS:
            for fold in FOLDS:
                for seed in SEEDS:
                    tasks.append((nm, suf, proto, recipe, fold, seed, inc_pol))

    by_recipe: Dict[str, List[Dict[str, Any]]] = {r: [] for r in TRAIN_RECIPES}
    t_cv0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        for i, res in enumerate(ex.map(_cv_task, tasks), 1):
            by_recipe[res["recipe"]].append(res)
            if i == 50 or i % 150 == 0:
                print(f"  LOOSV progress: {i}/{len(tasks)} fits ({time.perf_counter()-t_cv0:.1f}s)", flush=True)
    cv_wall_s = time.perf_counter() - t_cv0

    # Aggregate Phase 4A: C0 vs B1_clip_rho vs B1_w15 & W5a/W5b/W6 overall + per-pair
    recipe_overall: Dict[str, Any] = {}
    recipe_per_pair: Dict[str, Dict[str, Any]] = {}
    for recipe in TRAIN_RECIPES:
        rows = by_recipe[recipe]
        recipe_overall[recipe] = _agg_recipe(rows)
        pm: Dict[str, Any] = {}
        for nm, _, proto in RING_SPECS:
            sub = [r for r in rows if r["pair"] == nm and r["protocol"] == proto]
            pm[f"{nm}|{proto}"] = _agg_recipe(sub)
        recipe_per_pair[recipe] = pm

    # Correlation between actual test_null_FPR and wn_fpr_eval across all 150 B1_w15 & C0 fits
    corrs: Dict[str, Any] = {}
    for recipe in ("C0_baseline", "B1_clip_rho", "B1_w15"):
        rows = by_recipe[recipe]
        fte = np.array([r["fpr_te"] for r in rows], dtype=np.float64)
        wev = np.array([r["wn_fpr_eval_i8"] for r in rows], dtype=np.float64)
        wun = np.array([r["wn_fpr_unseen_i8"] for r in rows], dtype=np.float64)
        wpp = np.array([r["wn_fpr_pp_i8"] for r in rows], dtype=np.float64)
        corrs[recipe] = {
            "corr_fpr_te_vs_wn_eval": float(np.corrcoef(fte, wev)[0, 1]),
            "corr_wn_eval_vs_wn_unseen": float(np.corrcoef(wev, wun)[0, 1]),
            "corr_wn_eval_vs_wn_pperp": float(np.corrcoef(wev, wpp)[0, 1]),
            "mean_abs_diff_wn_ev_un": float(np.mean(np.abs(wev - wun))),
            "mean_abs_diff_wn_ev_pp": float(np.mean(np.abs(wev - wpp))),
            "n_fits_both_ev_and_te_gt_10pct": int(np.sum((wev > 0.10) & (fte > 0.10))),
        }

    # Aggregate Phase 4B: calibration/gating policies on B1_w15 LOOSV (150 fits)
    b1_rows = by_recipe["B1_w15"]
    policy_overall: Dict[str, Any] = {}
    policy_per_pair: Dict[str, Dict[str, Any]] = {}
    for pol in CAL_POLICIES:
        policy_overall[pol] = _agg_policy(b1_rows, pol)
        pm = {}
        for nm, _, proto in RING_SPECS:
            sub = [r for r in b1_rows if r["pair"] == nm and r["protocol"] == proto]
            pm[f"{nm}|{proto}"] = _agg_policy(sub, pol)
        policy_per_pair[pol] = pm

    # Stress summary across all 10 locked pairs (mean / max across 10 pairs)
    stress_keys = list(next(iter(locked_b1_w15.values()))["stress"].keys())
    stress_pols = list(next(iter(next(iter(locked_b1_w15.values()))["stress"].values())).keys())
    stress_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sk in stress_keys:
        stress_summary[sk] = {}
        for pn in stress_pols:
            vals = np.array([locked_b1_w15[k]["stress"][sk][pn] for k in locked_b1_w15], dtype=np.float64)
            stress_summary[sk][pn] = {
                "mean_fpr": float(vals.mean()),
                "max_fpr": float(vals.max()),
                "n_gt_10pct": int(np.sum(vals > FPR_WARN)),
            }

    # Timing probe (desktop CPU single-frame inference + energy_floor L2 norm)
    ds_t = load_gate0_dataset(DATA_DIR / "gate0_cranial_ring_skip5.npz")
    X_t = make_ring_tensor(
        reorder_std_to_rel_if_needed(compute_calibrated_fd_features(ds_t, ci_clip_abs=1.2), protocol="skip5_d6"),
        protocol="skip5_d6",
    )
    m_t = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=42)
    qp_t = m_t.quantize_int8_sim()
    xe_t = np.zeros((1, 2), dtype=np.float64)
    n_rep = 200
    t_inf0 = time.perf_counter()
    for ii in range(n_rep):
        m_t.forward_int8_sim(X_t[ii : ii + 1], qparams=qp_t, X_extra=xe_t)
    t_inf_ms = 1000.0 * (time.perf_counter() - t_inf0) / n_rep
    t_ef0 = time.perf_counter()
    for ii in range(n_rep):
        _ = float(np.linalg.norm(X_t[ii]))
    t_ef_us = 1e6 * (time.perf_counter() - t_ef0) / n_rep

    eq_fp = _verify_equivariance_and_footprint()
    total_wall_s = time.perf_counter() - t0

    summary: Dict[str, Any] = {
        "schema": "ring_wnfpr_ablation_summary_v1",
        "scope_tags": [
            ESTIMATED_INT8_BYTES_TAG,
            SIMULATED_INT8_EVAL_TAG,
            "DESKTOP_CPU_TIMING_ONLY",
            "SANDBOX_SINGLE_GEOMETRY",
            "NON_CLINICAL_PHANTOM",
            "MCU_NOT_YET_TESTED",
            "SYNTHETIC_SENSITIVITY_CHECK",
        ],
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "max_workers": max_workers,
        },
        "config": {
            "train_recipes": list(TRAIN_RECIPES),
            "cal_policies": list(CAL_POLICIES),
            "folds": list(FOLDS),
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "wn_n_loosv": WN_N,
            "wn_n_locked": WN_N_LOCKED,
            "wn_cal_n": WN_CAL_N,
            "fpr_warn": FPR_WARN,
            "p0_warn": P0_WARN,
            "eval_seed_base": 9000,
            "unseen_seed_base": 29000,
            "cal_seed_base": 55000,
        },
        "parity_vs_post_apply_b1_w15": {
            "file": "eidors_pipeline/demo_outputs/gate0_ring_b1_w15_post_apply_summary.json",
            "max_abs_delta_bal2_auroc_spec_rec": float(parity_max_diff),
        },
        "beta_theory_and_binomial_se": _beta_theory(n_null=64, alpha_warn=FPR_WARN),
        "loosv_correlations": corrs,
        "recipe_overall_150fits": recipe_overall,
        "recipe_per_pair_15fits": recipe_per_pair,
        "policy_overall_b1_w15_150fits": policy_overall,
        "policy_per_pair_b1_w15_15fits": policy_per_pair,
        "locked_sid4_b1_w15_n5k": locked_b1_w15,
        "locked_sid4_c0_n5k": locked_c0,
        "stress_locked_sid4_summary": stress_summary,
        "equivariance_and_footprint": eq_fp,
        "timing_desktop_cpu": {
            "int8_sim_ms_per_frame": round(t_inf_ms, 4),
            "efloor_l2_us_per_frame": round(t_ef_us, 3),
            "locked_wall_s": round(locked_wall_s, 2),
            "cv_wall_s": round(cv_wall_s, 2),
            "total_wall_s": round(total_wall_s, 2),
            "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
        },
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {OUT_JSON} (total_wall_s={total_wall_s:.1f}s)", flush=True)

    print("\n=== PHASE 4A/4B: TRAINING RECIPES (150 LOOSV FITS EACH) ===")
    print(f"{'recipe':22s} {'wnEv':>6s} {'wnMx':>6s} {'flEv':>6s} {'wnUn':>6s} {'flUn':>6s} {'wnPP':>6s} {'fprTe':>6s} {'Rec':>6s} {'Sp':>6s} {'bal2':>6s} {'S8':>6s} {'PE':>5s} {'p0Mx':>5s} {'eTr':>5s} {'eVa':>5s}")
    for r in TRAIN_RECIPES:
        v = recipe_overall[r]
        print(f"{r:22s} {v['wn_fpr_eval_mean']:6.4f} {v['wn_fpr_eval_max']:6.4f} {v['n_flagged_eval']:3d}/150 {v['wn_fpr_unseen_mean']:6.4f} {v['n_flagged_unseen']:3d}/150 {v['wn_fpr_pp_mean']:6.4f} {v['fpr_te_mean']:6.4f} {v['recall_mean']:6.4f} {v['spec_mean']:6.4f} {v['bal2_mean']:6.4f} {v['s8_mean']:6.4f} {v['pe_mm_mean']:5.2f} {v['prob_zero_max']:5.3f} {v['proj_e_tr_mean']:5.3f} {v['proj_e_va_mean']:5.3f}")

    print("\n=== PHASE 4B: CALIBRATION / GATE POLICIES ON B1_w15 (150 LOOSV FITS) ===")
    print(f"{'policy':20s} {'wnEv':>6s} {'evMx':>6s} {'flEv':>7s} {'wnUn':>6s} {'unMx':>6s} {'flUn':>7s} {'Rec':>6s} {'RecMn':>6s} {'Sp':>6s} {'wk5R':>6s} {'sm5R':>6s} {'zRej':>5s}")
    for pol in CAL_POLICIES:
        v = policy_overall[pol]
        print(f"{pol:20s} {v['wn_ev_mean']:6.4f} {v['wn_ev_max']:6.4f} {v['n_flagged_ev']:3d}/150 {v['wn_un_mean']:6.4f} {v['wn_un_max']:6.4f} {v['n_flagged_un']:3d}/150 {v['recall_mean']:6.4f} {v['recall_min']:6.4f} {v['spec_mean']:6.4f} {v['weak5_rej_mean']:6.4f} {v['small5_rej_mean']:6.4f} {v['zero_rej_rate']:5.2f}")


if __name__ == "__main__":
    main()
