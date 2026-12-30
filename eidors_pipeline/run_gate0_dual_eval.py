#!/usr/bin/env python3
"""Train & validate TinyML models across all 9 Gate 0 Dual-Interface datasets (Opsi 1).

Connects Gate 0 datasets (`eidors_pipeline/data/gate0_dual/*.npz`) directly to:
  - Lapis 1 (Robustness): per-subject `c_i` calibration + train-only `P_perp` + runtime `energy_floor` gate.
  - Lapis 2a (Ring `ring_g2a`): `SharedEquivCircCNN` (`CircCNN_shared_H8`, ~1.64 KiB est.)
    for BOTH `opp_unique_d8` (96 ch) AND `skip5_d6` (192 ch).
  - Lapis 2b (Planar `planar_4x4`): `TinyPlanarMLP` (~2-4 KiB est.)
    for `bin` + `2-Class (Resistive vs Conductive)` + `Quad4` + `(u, v, depth_norm)`.
  - Safety audits: `shape_max95_Mval` calibration + `audit_zero_and_white_noise_fpr`.

Exports:
  - `eidors_pipeline/demo_outputs/gate0_validation_summary.json`
  - `eidors_pipeline/demo_outputs/gate0_validation_summary.md`
  - `eidors_pipeline/data/gate0_tinyml_overlays.mat` (REAL TinyML predictions for 3D Glass-Mesh!)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    SharedEquivCircCNN,
    _roc_auc_binary,
    audit_zero_and_white_noise_fpr,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    fit_w3a_wn_q95_max_threshold,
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
from src.planar_tinyml import TinyPlanarMLP, audit_planar_zero_and_white_noise_fpr

PIPE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PIPE_DIR / "data" / "gate0_dual"
OUT_DIR = PIPE_DIR / "demo_outputs"
OVERLAY_MAT = PIPE_DIR / "data" / "gate0_tinyml_overlays.mat"

# Subject splits strictly disjoint (Anti-Slip Rule #2)
TRAIN_SIDS = (0, 1, 2)
VAL_SIDS = (3,)
TEST_SIDS = (4,)


def _balanced_acc_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m0 = y_true == 0
    m1 = y_true == 1
    r0 = float(np.mean(y_pred[m0] == 0)) if np.any(m0) else 0.0
    r1 = float(np.mean(y_pred[m1] == 1)) if np.any(m1) else 0.0
    return 0.5 * (r0 + r1)


def _eval_ring_dataset(
    ds: Gate0Dataset,
    name: str,
    proto_tag: str,
    seed: int = 42,
    *,
    ring_mode: str = "legacy",
    th_policy: str = "legacy",
    train_sids: Tuple[int, ...] = TRAIN_SIDS,
    val_sids: Tuple[int, ...] = VAL_SIDS,
    test_sids: Tuple[int, ...] = TEST_SIDS,
    wn_samples: int = 100,
    wn_cal_n: int = 500,
    wn_cal_seed: Optional[int] = None,
    wn_audit_seed: Optional[int] = None,
    wn_unseen_seed: Optional[int] = None,
) -> Tuple[Dict, Dict]:
    if ring_mode not in ("legacy", "b1_clip_rho", "b1_w15"):
        raise ValueError(f"Unsupported ring_mode={ring_mode!r}")
    if th_policy not in ("legacy", "w3a_wn_q95_max"):
        raise ValueError(f"Unsupported th_policy={th_policy!r}")
    use_clip = ring_mode in ("b1_clip_rho", "b1_w15")
    use_rho = ring_mode in ("b1_clip_rho", "b1_w15")
    w_2cls = 1.5 if ring_mode == "b1_w15" else 0.6
    ci_clip_abs: Optional[float] = 1.2 if use_clip else None

    splits = split_disjoint_subjects(ds.subject_id, train_subjects=train_sids, val_subjects=val_sids, test_subjects=test_sids)
    m_tr, m_va, m_te = splits["train"], splits["val"], splits["test"]

    X_all = reorder_std_to_rel_if_needed(
        compute_calibrated_fd_features(ds, ci_clip_abs=ci_clip_abs),
        protocol=ds.protocol,
        sensor_type=ds.sensor_type,
        input_rel_order=False,
    )
    U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=12)
    X_proj = apply_pperp_real(X_all, U_nuis)
    null_tr = X_proj[m_tr][ds.label_bin[m_tr] == 0]
    e_floor = float(np.quantile(np.linalg.norm(null_tr, axis=1), 0.05)) if len(null_tr) else 0.0

    R_all = make_ring_tensor(X_proj, protocol=ds.protocol, normalize_l2=False)

    # Normalize (x, y) coordinates to [-1, 1]
    pos_all = ds.label_bin == 1
    cx_ref = 0.5 * (float(ds.extent_mm[0]) + float(ds.extent_mm[1]))
    cy_ref = 0.5 * (float(ds.extent_mm[2]) + float(ds.extent_mm[3]))
    xy_scale = 0.5 * max(float(ds.extent_mm[1] - ds.extent_mm[0]), float(ds.extent_mm[3] - ds.extent_mm[2]), 1.0)
    y_xy = np.zeros((ds.n_samples, 2), dtype=np.float64)
    y_xy[pos_all, 0] = np.clip((ds.lesion_xyz_r[pos_all, 0] - cx_ref) / xy_scale, -1.0, 1.0)
    y_xy[pos_all, 1] = np.clip((ds.lesion_xyz_r[pos_all, 1] - cy_ref) / xy_scale, -1.0, 1.0)
    y_2cls = ds.label_2cls if ds.label_2cls is not None else np.full(ds.n_samples, -1, dtype=np.int64)

    ex_tr = ex_va = ex_te = None
    extra_2cls_dim = 0
    if use_rho:
        rho_all = compute_dataset_rho_perp_2d(ds, clip_abs=1.2, rho_clip=5.0)
        tr_pos_m = m_tr & (ds.label_bin == 1)
        rho_mu = rho_all[tr_pos_m].mean(axis=0, keepdims=True)
        rho_sd = np.maximum(rho_all[tr_pos_m].std(axis=0, keepdims=True), 1e-6)
        rho_s = (rho_all - rho_mu) / rho_sd
        ex_tr, ex_va, ex_te = rho_s[m_tr], rho_s[m_va], rho_s[m_te]
        extra_2cls_dim = 2

    # SharedEquivCircCNN.fit() already computes pos_wc (n_neg / n_pos) at
    # src/circ_cnn_shared.py (using pos_weight_2cls=1.0 only for M_val checkpoint loss).
    model = SharedEquivCircCNN(
        C_in=int(R_all.shape[2]),
        hidden_ch=8,
        include_xy=True,
        extra_2cls_dim=extra_2cls_dim,
        seed=seed,
    )
    hist = model.fit(
        R_all[m_tr], ds.label_bin[m_tr], y_2cls[m_tr], ds.sector8[m_tr], y_xy[m_tr],
        R_all[m_va], ds.label_bin[m_va], y_2cls[m_va], ds.sector8[m_va], y_xy[m_va],
        epochs=65, batch_size=32, lr=4e-3, w_2cls=w_2cls, seed=seed,
        X_extra_tr=ex_tr, X_extra_va=ex_va,
    )
    best_ep = int(np.argmin([h["val_loss"] for h in hist])) + 1
    best_vl = float(min(h["val_loss"] for h in hist))

    va_i8 = model.forward_int8_sim(R_all[m_va], X_extra=ex_va)
    va_null = ds.label_bin[m_va] == 0
    noise_std = float(np.std(R_all[m_va][va_null])) if np.any(va_null) else 1e-4
    eff_noise_std = max(noise_std, 1e-6)
    w3a_info: Optional[Dict] = None
    if th_policy == "w3a_wn_q95_max":
        te_sid_i = int(test_sids[0])
        eff_cal_seed = int(55000 + te_sid_i * 100 + seed) if wn_cal_seed is None else int(wn_cal_seed)
        eff_audit_seed = int(9000 + te_sid_i * 100 + seed) if wn_audit_seed is None else int(wn_audit_seed)
        eff_unseen_seed = int(29000 + te_sid_i * 100 + seed) if wn_unseen_seed is None else int(wn_unseen_seed)
        if eff_audit_seed == eff_unseen_seed:
            raise ValueError(f"wn_audit_seed ({eff_audit_seed}) must differ from wn_unseen_seed ({eff_unseen_seed})")
        w3a_info = fit_w3a_wn_q95_max_threshold(
            model,
            va_i8["bin"][va_null],
            ds.subject_id[m_va][va_null],
            noise_std=eff_noise_std,
            alpha=0.05,
            wn_cal_n=wn_cal_n,
            cal_seed=eff_cal_seed,
            use_int8_sim=True,
            disjoint_from_seeds=(int(seed), eff_audit_seed, eff_unseen_seed),
        )
        th_val = float(w3a_info["threshold"])
    else:
        eff_audit_seed = int(seed) if wn_audit_seed is None else int(wn_audit_seed)
        eff_unseen_seed = None
        ths = fit_null_thresholds(va_i8["bin"][va_null], ds.subject_id[m_va][va_null], alpha=0.05)
        th_val = float(ths.get("shape_max95_Mval", ths.get("val_th_95", 0.0)))

    te_fp = model.predict(R_all[m_te], X_extra=ex_te)
    te_i8 = model.forward_int8_sim(R_all[m_te], X_extra=ex_te)
    te_yb = ds.label_bin[m_te]
    te_pos, te_neg = te_yb == 1, te_yb == 0
    diag = evaluate_threshold_diagnostics(te_i8["bin"][te_pos], te_i8["bin"][te_neg], th_val, neg_shape_ids=ds.subject_id[m_te][te_neg])
    auroc = float(_roc_auc_binary(te_yb, te_i8["bin"]))

    # 2-class (Resistive vs Conductive) on positive test samples (forward_int8_sim returns sigmoid probs)
    te_2 = y_2cls[m_te][te_pos]
    p2_i8 = te_i8["2cls"][te_pos]
    p2_fp = te_fp["2cls"][te_pos]
    pred_2 = (p2_i8 >= 0.5).astype(np.int64)
    has_2 = len(np.unique(te_2)) >= 2
    bal2 = _balanced_acc_binary(te_2, pred_2) if has_2 else float("nan")
    bal2_fp = _balanced_acc_binary(te_2, (p2_fp >= 0.5).astype(np.int64)) if has_2 else float("nan")
    auc2_i8 = float(_roc_auc_binary(te_2, p2_i8)) if has_2 else float("nan")
    max_i8_fp_2cls = float(np.max(np.abs(p2_i8 - p2_fp))) if len(p2_i8) else 0.0
    mean_i8_fp_2cls = float(np.mean(np.abs(p2_i8 - p2_fp))) if len(p2_i8) else 0.0

    # Sector8 + ±1 + PE (mm)
    p_s8 = np.argmax(te_i8["s8"], axis=1)
    t_s8 = ds.sector8[m_te]
    s8_acc = float(np.mean(p_s8[te_pos] == t_s8[te_pos]))
    d_sec = np.minimum((p_s8[te_pos] - t_s8[te_pos]) % 8, (t_s8[te_pos] - p_s8[te_pos]) % 8)
    s8_pm1 = float(np.mean(d_sec <= 1))

    pred_xy_mm = te_i8["xy"] * xy_scale + np.array([cx_ref, cy_ref])
    true_xyz = ds.lesion_xyz_r[m_te]
    pe_arr = np.linalg.norm(pred_xy_mm[te_pos] - true_xyz[te_pos, :2], axis=1)
    pe_med = float(np.median(pe_arr))

    wn_aud = audit_zero_and_white_noise_fpr(
        model,
        thresholds={"cal_th": th_val},
        noise_std=eff_noise_std,
        n_samples=wn_samples,
        use_int8_sim=True,
        seed=eff_audit_seed,
    )
    wn_aud_unseen: Optional[Dict] = None
    if eff_unseen_seed is not None:
        wn_aud_unseen = audit_zero_and_white_noise_fpr(
            model,
            thresholds={"cal_th": th_val},
            noise_std=eff_noise_std,
            n_samples=wn_samples,
            use_int8_sim=True,
            seed=eff_unseen_seed,
        )
    fp = model.estimate_int8_bytes_and_macs()
    extra_scaler_b = 16 if extra_2cls_dim > 0 else 0

    # Pick representative median-error positive test sample for 3D Glass-Mesh overlay
    pos_indices = np.where(te_pos)[0]
    rep_k = int(np.argmin(np.abs(pe_arr - pe_med)))
    rep_idx = int(pos_indices[rep_k])
    overlay = {
        "true_xyz_mm": true_xyz[rep_idx, :3].astype(np.float64),
        "true_r_mm": np.float64(true_xyz[rep_idx, 3]),
        "pred_xyz_mm": np.array([pred_xy_mm[rep_idx, 0], pred_xy_mm[rep_idx, 1], true_xyz[rep_idx, 2]], dtype=np.float64),
        "pe_mm": np.float64(pe_arr[rep_k]),
        "true_s8": np.int32(t_s8[rep_idx]),
        "pred_s8": np.int32(p_s8[rep_idx]),
        "auroc": np.float64(auroc),
        "spec": np.float64(diag["spec"]),
        "recall": np.float64(diag["recall"]),
        "s8_acc": np.float64(s8_acc),
        "bal2": np.float64(0.0 if np.isnan(bal2) else bal2),
    }

    metrics = {
        "pair": name,
        "sensor": "ring_g2a",
        "protocol": proto_tag,
        "ring_mode": ring_mode,
        "feature_contract": "DUAL_FD_PLUS_ALPHA_V2_RES" if use_rho else "PURE_FDEIT",
        "w_2cls": w_2cls,
        "ci_clip_abs": ci_clip_abs,
        "model": "CircCNN_shared_H8",
        "n_train": int(m_tr.sum()), "n_val": int(m_va.sum()), "n_test_unseen": int(m_te.sum()),
        "auroc_i8": round(auroc, 4),
        "recall_cal": round(float(diag["recall"]), 4),
        "spec_cal": round(float(diag["spec"]), 4),
        "bal2_i8": round(float(bal2), 4) if not np.isnan(bal2) else None,
        "bal2_fp64": round(float(bal2_fp), 4) if not np.isnan(bal2_fp) else None,
        "auroc_2cls": round(float(auc2_i8), 4) if not np.isnan(auc2_i8) else None,
        "max_abs_i8_fp64_2cls": round(max_i8_fp_2cls, 4),
        "mean_abs_i8_fp64_2cls": round(mean_i8_fp_2cls, 4),
        "sector8_acc": round(s8_acc, 4),
        "sector8_pm1": round(s8_pm1, 4),
        "pe_median_mm": round(pe_med, 2),
        "logit_zero": round(float(wn_aud["logit_zero"]), 4),
        "wn_prob_zero": round(float(wn_aud["prob_zero"]), 4),
        "wn_fpr": round(float(wn_aud["white_noise_fpr"]["cal_th"]), 4),
        "wn_samples": int(wn_samples),
        "flagged": bool(wn_aud["flagged"]),
        "best_epoch": best_ep,
        "best_val_loss": round(best_vl, 6),
        "energy_floor": float(e_floor),
        "int8_bytes_est": int(fp["est_int8_bytes_4head"]),
        "extra_scaler_bytes_fp32": int(extra_scaler_b),
        "total_est_bytes_4head": int(fp["est_int8_bytes_4head"] + extra_scaler_b),
        "macs_est": int(fp["macs_4head_worst"]),
        "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
    }
    if w3a_info is not None and wn_aud_unseen is not None:
        metrics.update(
            {
                "th_policy": "w3a_wn_q95_max",
                "th_val": round(th_val, 6),
                "th_val_q95": round(float(w3a_info["val_th_95"]), 6),
                "th_conformal_95": round(float(w3a_info["conformal_95"]), 6),
                "th_wn_cal_q95": round(float(w3a_info["wn_cal_q95"]), 6),
                "th_binding_source": str(w3a_info["binding_source"]),
                "wn_cal_n": int(w3a_info["wn_cal_n"]),
                "wn_cal_seed": int(w3a_info["cal_seed"]),
                "wn_audit_seed": int(eff_audit_seed),
                "wn_unseen_seed": int(eff_unseen_seed),
                "wn_fpr_unseen": round(float(wn_aud_unseen["white_noise_fpr"]["cal_th"]), 4),
                "flagged_unseen": bool(wn_aud_unseen["flagged"]),
                "noise_std": eff_noise_std,
            }
        )
    return metrics, overlay


def _eval_planar_dataset(ds: Gate0Dataset, name: str, proto_tag: str, seed: int = 42) -> Tuple[Dict, Dict]:
    splits = split_disjoint_subjects(ds.subject_id, train_subjects=TRAIN_SIDS, val_subjects=VAL_SIDS, test_subjects=TEST_SIDS)
    m_tr, m_va, m_te = splits["train"], splits["val"], splits["test"]

    X_all = compute_calibrated_fd_features(ds)
    U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=12)
    X_proj = apply_pperp_real(X_all, U_nuis)
    null_tr = X_proj[m_tr][ds.label_bin[m_tr] == 0]
    e_floor = float(np.quantile(np.linalg.norm(null_tr, axis=1), 0.05)) if len(null_tr) else 0.0

    # Local patch tangent coords (u, v, depth)
    el_xyz = np.asarray(ds.el_xyz_mm, dtype=np.float64)
    p_ctr = el_xyz.mean(axis=0)
    is_z_patch = name.startswith("breast")
    uv_scale = max(float(np.max(np.abs(el_xyz[:, 0] - p_ctr[0]))), 20.0) * 1.25
    depth_max = 50.0 if (is_z_patch or name.startswith("thigh")) else 38.0

    pos_all = ds.label_bin == 1
    y_uvd = np.zeros((ds.n_samples, 3), dtype=np.float64)
    if is_z_patch:
        u_raw = ds.lesion_xyz_r[pos_all, 0] - p_ctr[0]
        v_raw = ds.lesion_xyz_r[pos_all, 1] - p_ctr[1]
        d_raw = np.abs(ds.lesion_xyz_r[pos_all, 2] - p_ctr[2])
    else:
        u_raw = ds.lesion_xyz_r[pos_all, 0] - p_ctr[0]
        v_raw = ds.lesion_xyz_r[pos_all, 2] - p_ctr[2]
        d_raw = np.abs(ds.lesion_xyz_r[pos_all, 1] - p_ctr[1])
    y_uvd[pos_all, 0] = np.clip(u_raw / uv_scale, -1.0, 1.0)
    y_uvd[pos_all, 1] = np.clip(v_raw / uv_scale, -1.0, 1.0)
    y_uvd[pos_all, 2] = np.clip(d_raw / depth_max, 0.0, 1.0)
    y_2cls = ds.label_2cls if ds.label_2cls is not None else np.full(ds.n_samples, -1, dtype=np.int64)

    model = TinyPlanarMLP(d_in=int(X_proj.shape[1]), h1=20, h2=12, seed=seed)
    model.fit(
        X_proj[m_tr], ds.label_bin[m_tr], y_2cls[m_tr], ds.sector8[m_tr], y_uvd[m_tr],
        X_proj[m_va], ds.label_bin[m_va],
        epochs=90, batch_size=32, lr=5e-3, w_2cls=0.6, w_q4=0.8, w_uvd=1.0, seed=seed,
    )

    # Sigmoid probabilities [0, 1] align planar calibration & audits with _eval_ring_dataset
    va_i8 = model.forward_int8_sim(X_proj[m_va], return_probs=True)
    va_null = ds.label_bin[m_va] == 0
    ths = fit_null_thresholds(va_i8["bin"][va_null], ds.subject_id[m_va][va_null], alpha=0.05)
    th_val = float(ths.get("shape_max95_Mval", ths.get("val_th_95", 0.0)))

    te_i8 = model.forward_int8_sim(X_proj[m_te], return_probs=True)
    te_yb = ds.label_bin[m_te]
    te_pos, te_neg = te_yb == 1, te_yb == 0
    diag = evaluate_threshold_diagnostics(te_i8["bin"][te_pos], te_i8["bin"][te_neg], th_val, neg_shape_ids=ds.subject_id[m_te][te_neg])
    auroc = float(_roc_auc_binary(te_yb, te_i8["bin"]))

    # 2-class (Resistive vs Conductive) on positive test samples (sigmoid probs in [0, 1])
    te_2 = y_2cls[m_te][te_pos]
    pred_2 = (te_i8["2cls"][te_pos] >= 0.5).astype(np.int64)
    bal2 = _balanced_acc_binary(te_2, pred_2) if len(np.unique(te_2)) >= 2 else float("nan")

    p_q4 = np.argmax(te_i8["quad4"], axis=1)
    t_q4 = ds.sector8[m_te]
    q4_acc = float(np.mean(p_q4[te_pos] == t_q4[te_pos]))

    pred_uv = te_i8["uvd"][:, :2] * uv_scale
    true_uv = y_uvd[m_te, :2] * uv_scale
    pred_d = te_i8["uvd"][:, 2] * depth_max
    true_d = y_uvd[m_te, 2] * depth_max
    pe_uv = float(np.median(np.linalg.norm(pred_uv[te_pos] - true_uv[te_pos], axis=1)))
    pe_d = float(np.median(np.abs(pred_d[te_pos] - true_d[te_pos])))

    # Zero-input & white-noise FPR audit on X_proj space (prob >= th_val, matching diagnostics)
    n_std = float(np.std(X_proj[m_va][va_null])) if np.any(va_null) else 1e-4
    wn_aud = audit_planar_zero_and_white_noise_fpr(
        model,
        thresholds={"cal_th": th_val},
        noise_std=max(n_std, 1e-6),
        n_samples=100,
        use_int8_sim=True,
        seed=seed,
    )
    z_prob = float(wn_aud["prob_zero"])
    wn_fpr = float(wn_aud["white_noise_fpr"]["cal_th"])
    fp = model.estimate_int8_bytes_and_macs()

    # Representative overlay point
    true_xyz = ds.lesion_xyz_r[m_te]
    pos_idx = np.where(te_pos)[0]
    err_uv = np.linalg.norm(pred_uv[te_pos] - true_uv[te_pos], axis=1)
    rep_k = int(np.argmin(np.abs(err_uv - pe_uv)))
    rep_idx = int(pos_idx[rep_k])
    if is_z_patch:
        px, py, pz = p_ctr[0] + pred_uv[rep_idx, 0], p_ctr[1] + pred_uv[rep_idx, 1], p_ctr[2] - pred_d[rep_idx]
    else:
        px, py, pz = p_ctr[0] + pred_uv[rep_idx, 0], p_ctr[1] - pred_d[rep_idx], p_ctr[2] + pred_uv[rep_idx, 1]
    overlay = {
        "true_xyz_mm": true_xyz[rep_idx, :3].astype(np.float64),
        "true_r_mm": np.float64(true_xyz[rep_idx, 3]),
        "pred_xyz_mm": np.array([px, py, pz], dtype=np.float64),
        "pe_mm": np.float64(err_uv[rep_k]),
        "pe_depth_mm": np.float64(abs(pred_d[rep_idx] - true_d[rep_idx])),
        "true_q4": np.int32(t_q4[rep_idx]),
        "pred_q4": np.int32(p_q4[rep_idx]),
        "auroc": np.float64(auroc),
        "spec": np.float64(diag["spec"]),
        "recall": np.float64(diag["recall"]),
        "q4_acc": np.float64(q4_acc),
        "bal2": np.float64(0.0 if np.isnan(bal2) else bal2),
    }

    metrics = {
        "pair": name,
        "sensor": "planar_4x4",
        "protocol": proto_tag,
        "model": "TinyPlanarMLP_20_12",
        "n_train": int(m_tr.sum()), "n_val": int(m_va.sum()), "n_test_unseen": int(m_te.sum()),
        "auroc_i8": round(auroc, 4),
        "recall_cal": round(float(diag["recall"]), 4),
        "spec_cal": round(float(diag["spec"]), 4),
        "bal2_i8": round(float(bal2), 4) if not np.isnan(bal2) else None,
        "quad4_acc": round(q4_acc, 4),
        "pe_uv_median_mm": round(pe_uv, 2),
        "pe_depth_median_mm": round(pe_d, 2),
        "wn_prob_zero": round(z_prob, 4),
        "wn_fpr": round(wn_fpr, 4),
        "energy_floor": float(e_floor),
        "int8_bytes_est": int(fp["est_int8_bytes_4head"]),
        "macs_est": int(fp["macs_4head_worst"]),
        "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
    }
    if w3a_info is not None and wn_aud_unseen is not None:
        metrics.update(
            {
                "th_policy": "w3a_wn_q95_max",
                "th_val": round(th_val, 6),
                "th_val_q95": round(float(w3a_info["val_th_95"]), 6),
                "th_conformal_95": round(float(w3a_info["conformal_95"]), 6),
                "th_wn_cal_q95": round(float(w3a_info["wn_cal_q95"]), 6),
                "th_binding_source": str(w3a_info["binding_source"]),
                "wn_cal_n": int(w3a_info["wn_cal_n"]),
                "wn_cal_seed": int(w3a_info["cal_seed"]),
                "wn_audit_seed": int(eff_audit_seed),
                "wn_unseen_seed": int(eff_unseen_seed),
                "wn_fpr_unseen": round(float(wn_aud_unseen["white_noise_fpr"]["cal_th"]), 4),
                "flagged_unseen": bool(wn_aud_unseen["flagged"]),
                "noise_std": eff_noise_std,
            }
        )
    return metrics, overlay


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Gate 0 Dual-Interface TinyML evaluation.")
    parser.add_argument(
        "--ring-mode",
        choices=("legacy", "b1_clip_rho", "b1_w15"),
        default="legacy",
        help="Opt-in ring_g2a feature/training mode (default: legacy).",
    )
    parser.add_argument(
        "--th-policy",
        choices=("legacy", "w3a_wn_q95_max"),
        default="legacy",
        help="Opt-in ring_g2a threshold calibration policy (default: legacy).",
    )
    parser.add_argument("--wn-cal-n", type=int, default=500, help="Calibration white-noise draws for w3a_wn_q95_max.")
    parser.add_argument("--ring-only", action="store_true", help="Evaluate only the 10 ring_g2a runs.")
    parser.add_argument("--wn-samples", type=int, default=100, help="White-noise audit sample count.")
    parser.add_argument("--out-json", type=str, default=None, help="Override output JSON path.")
    parser.add_argument("--no-overlay", action="store_true", help="Skip overwriting gate0_tinyml_overlays.mat.")
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ring_names = ["cranial_ring", "thorax_ring", "calf_ring", "thigh_ring", "forearm_ring"]
    planar_names = ["breast_planar", "calf_planar", "thigh_planar", "forearm_planar"]

    all_metrics: List[Dict] = []
    overlays: Dict[str, Dict] = {}

    for nm in ring_names:
        for suf, proto_tag in (("", "opp_unique_d8"), ("_skip5", "skip5_d6")):
            p = DATA_DIR / f"gate0_{nm}{suf}.npz"
            if not p.exists():
                continue
            ds = load_gate0_dataset(p)
            m, ov = _eval_ring_dataset(
                ds,
                nm,
                proto_tag,
                seed=42,
                ring_mode=args.ring_mode,
                th_policy=args.th_policy,
                wn_samples=args.wn_samples,
                wn_cal_n=args.wn_cal_n,
            )
            all_metrics.append(m)
            if suf == "_skip5" or f"{nm}" not in overlays:
                overlays[f"{nm}_{proto_tag}"] = ov
            print(
                f"  [RING  {nm:14s} | {proto_tag:13s}] AUROC={m['auroc_i8']:.3f} R={m['recall_cal']:.3f} "
                f"Sp={m['spec_cal']:.3f} 2cls={m['bal2_i8']} S8={m['sector8_acc']:.3f} (±1:{m['sector8_pm1']:.3f}) "
                f"PE={m['pe_median_mm']:.1f}mm  {m['total_est_bytes_4head']}B",
                flush=True,
            )

    if not args.ring_only:
        for nm in planar_names:
            for suf, proto_tag in (("", "planar_cross_96"), ("_skip5", "planar_hybrid_192")):
                p = DATA_DIR / f"gate0_{nm}{suf}.npz"
                if not p.exists():
                    continue
                ds = load_gate0_dataset(p)
                m, ov = _eval_planar_dataset(ds, nm, proto_tag, seed=42)
                all_metrics.append(m)
                if suf == "_skip5" or f"{nm}" not in overlays:
                    overlays[f"{nm}_{proto_tag}"] = ov
                print(
                    f"  [PATCH {nm:14s} | {proto_tag:17s}] AUROC={m['auroc_i8']:.3f} R={m['recall_cal']:.3f} "
                    f"Sp={m['spec_cal']:.3f} 2cls={m['bal2_i8']} Q4={m['quad4_acc']:.3f} "
                    f"PE_uv={m['pe_uv_median_mm']:.1f}mm PE_z={m['pe_depth_median_mm']:.1f}mm  {m['int8_bytes_est']}B",
                    flush=True,
                )

    sum_json = pathlib.Path(args.out_json) if args.out_json else (OUT_DIR / "gate0_validation_summary.json")
    sum_json.write_text(json.dumps({"results": all_metrics}, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {sum_json}", flush=True)
    if not args.no_overlay:
        sio.savemat(str(OVERLAY_MAT), overlays, do_compression=True)
        print(f"SAVED -> {OVERLAY_MAT}", flush=True)


if __name__ == "__main__":
    main()
