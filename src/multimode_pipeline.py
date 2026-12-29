"""Unified multi-area QUICK-EIT pipeline (`cranial` | `extremity` | `thorax` | `breast`).

Connects the standardized Gate 0 dataset schema (`src/dataset_schema.py`) directly to:
  - Lapis 1 (Robustness): dual-freq `c_i` calibration, train-only `P_perp` nuisance
    projection, and runtime energy-floor quality gate.
  - Lapis 2 (TinyML MCU): pure-NumPy `SharedEquivCircCNN` (`CircCNN_shared_H8`,
    `~1.64 KiB` / mode `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`) + `shape_max95_Mval`
    calibration + `audit_zero_and_white_noise_fpr`.
  - Lapis 3 Hook (Deep Learning): `export_dl_tensors` exposing aligned `(X_ring, mask_3d)`
    pairs with zero schema rework.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    SharedEquivCircCNN,
    _roc_auc_binary,
    audit_zero_and_white_noise_fpr,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    make_ring_tensor,
)
from src.dataset_schema import Gate0Dataset, split_disjoint_subjects
from src.features import calibrate_ci_complex
from src.robust_pperp import to_real


@dataclass
class MultiModeArtifacts:
    """Trained per-mode artifacts for inference and visual MRI/Anatomy-vs-EIT demo."""

    mode: str
    protocol: str
    model: SharedEquivCircCNN
    U_nuis: np.ndarray            # (2M, r) real nuisance basis fit on train nulls only
    energy_floor: float           # runtime energy-floor gate threshold (train null p05)
    thresholds: Dict[str, float]
    xy_scale_mm: float
    metrics: Dict[str, Any]
    test_indices: np.ndarray
    test_preds_int8: Dict[str, np.ndarray]


def compute_calibrated_fd_features(ds: Gate0Dataset) -> np.ndarray:
    """Compute per-subject `c_i`-calibrated real-stacked `[Re; Im]` fdEIT features `(N, 2M)`."""
    N, M = ds.V_10k.shape
    out = np.zeros((N, 2 * M), dtype=np.float64)
    for i in range(N):
        sid = int(ds.subject_id[i])
        v1h = ds.V_ref_10k[sid]
        v2h = ds.V_ref_100k[sid]
        cal = calibrate_ci_complex(ds.V_10k[i], ds.V_100k[i], v1h, v2h)
        norm2 = max(float(np.linalg.norm(v2h)), 1e-30)
        out[i] = to_real(cal["ddv_fd_c"] / norm2)
    return out


def fit_train_null_pperp(
    X_real_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    *,
    max_rank: int = 12,
    energy_keep: float = 0.90,
) -> np.ndarray:
    """Fit an orthonormal real nuisance basis strictly on `train` null frames (zero test peeking)."""
    nulls = X_real_tr[y_bin_tr == 0]
    if nulls.shape[0] < 4:
        return np.zeros((X_real_tr.shape[1], 0), dtype=np.float64)
    centered = nulls - nulls.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    e_tot = float(np.sum(s ** 2))
    if e_tot <= 1e-30:
        return np.zeros((X_real_tr.shape[1], 0), dtype=np.float64)
    cum = np.cumsum(s ** 2) / e_tot
    r_e = int(np.searchsorted(cum, energy_keep) + 1)
    r = max(1, min(int(max_rank), r_e, vt.shape[0], X_real_tr.shape[1] // 4))
    return vt[:r].T.copy()


def apply_pperp_real(X_real: np.ndarray, U_nuis: np.ndarray) -> np.ndarray:
    """Project out nuisance subspace: `X_proj = X - (X @ U) @ U.T`."""
    if U_nuis.shape[1] == 0:
        return X_real.copy()
    return X_real - (X_real @ U_nuis) @ U_nuis.T


def export_dl_tensors(
    ds: Gate0Dataset,
    U_nuis: np.ndarray,
    split_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Lapis 3 Hook: export aligned `(X_ring, mask_3d, anatomy_slice)` for Deep Learning."""
    X_raw = compute_calibrated_fd_features(ds)[split_mask]
    X_proj = apply_pperp_real(X_raw, U_nuis)
    X_ring = make_ring_tensor(X_proj, protocol=ds.protocol, normalize_l2=False)
    return {
        "X_ring": X_ring,
        "mask_3d": ds.mask_3d[split_mask],
        "anatomy_slice": ds.anatomy_slice,
        "label_bin": ds.label_bin[split_mask],
        "sector8": ds.sector8[split_mask],
        "lesion_xyz_r": ds.lesion_xyz_r[split_mask],
    }


def train_and_evaluate_mode(
    ds: Gate0Dataset,
    *,
    train_subjects: Sequence[int] = (0, 1, 2),
    val_subjects: Sequence[int] = (3,),
    test_subjects: Sequence[int] = (4,),
    hidden_ch: int = 8,
    epochs: int = 60,
    pperp_max_rank: int = 24,
    seed: int = 42,
) -> MultiModeArtifacts:
    """Run Lapis 1 + Lapis 2 end-to-end on a Gate 0 dataset with strictly disjoint subjects."""
    splits = split_disjoint_subjects(
        ds.subject_id,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        test_subjects=test_subjects,
    )
    m_tr, m_va, m_te = splits["train"], splits["val"], splits["test"]

    # Lapis 1: c_i calibration + train-only P_perp + runtime energy-floor gate
    X_all = compute_calibrated_fd_features(ds)
    U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=pperp_max_rank)
    X_proj = apply_pperp_real(X_all, U_nuis)

    null_norms_tr = np.linalg.norm(X_proj[m_tr][ds.label_bin[m_tr] == 0], axis=1)
    energy_floor = float(np.quantile(null_norms_tr, 0.05)) if len(null_norms_tr) else 0.0

    # Ring tensor (no implicit L2 normalization, preserving energy contrast per af0f01a/552e9c6)
    R_all = make_ring_tensor(X_proj, protocol=ds.protocol, normalize_l2=False)

    # Normalize lesion (x, y) coordinates to [-1, 1] for SharedEquivCircCNN xy head
    pos_all = ds.label_bin == 1
    if ds.extent_mm is not None:
        cx_ref = 0.5 * (float(ds.extent_mm[0]) + float(ds.extent_mm[1]))
        cy_ref = 0.5 * (float(ds.extent_mm[2]) + float(ds.extent_mm[3]))
        xy_scale_mm = 0.5 * max(
            float(ds.extent_mm[1] - ds.extent_mm[0]),
            float(ds.extent_mm[3] - ds.extent_mm[2]),
            1.0,
        )
    else:
        cx_ref, cy_ref = 0.0, 0.0
        xy_scale_mm = max(
            float(np.max(np.linalg.norm(ds.lesion_xyz_r[pos_all, :2], axis=1))) if np.any(pos_all) else 100.0,
            1.0,
        )
    y_xy_all = np.zeros((ds.n_samples, 2), dtype=np.float64)
    y_xy_all[pos_all, 0] = np.clip((ds.lesion_xyz_r[pos_all, 0] - cx_ref) / xy_scale_mm, -1.0, 1.0)
    y_xy_all[pos_all, 1] = np.clip((ds.lesion_xyz_r[pos_all, 1] - cy_ref) / xy_scale_mm, -1.0, 1.0)

    # Single-class pathology placeholder for 2-cls head (-1 disables 2-cls loss cleanly)
    y_2cls_all = np.full(ds.n_samples, -1, dtype=np.int64)

    # Lapis 2: TinyML SharedEquivCircCNN (CircCNN_shared_H8)
    model = SharedEquivCircCNN(
        C_in=int(R_all.shape[2]),
        hidden_ch=hidden_ch,
        include_xy=True,
        seed=seed,
    )
    model.fit(
        R_all[m_tr],
        ds.label_bin[m_tr],
        y_2cls_all[m_tr],
        ds.sector8[m_tr],
        y_xy_all[m_tr],
        R_all[m_va],
        ds.label_bin[m_va],
        y_2cls_all[m_va],
        ds.sector8[m_va],
        y_xy_all[m_va],
        epochs=epochs,
        batch_size=32,
        lr=4e-3,
        w_2cls=0.0,
        seed=seed,
    )

    # Threshold calibration strictly on validation nulls
    va_out_i8 = model.forward_int8_sim(R_all[m_va])
    va_null = ds.label_bin[m_va] == 0
    thresholds = fit_null_thresholds(
        va_out_i8["bin"][va_null],
        ds.subject_id[m_va][va_null],
        alpha=0.05,
    )

    # Unseen OOD test evaluation (SIMULATED_INT8_EVAL)
    te_out_i8 = model.forward_int8_sim(R_all[m_te])
    te_ybin = ds.label_bin[m_te]
    te_s8 = ds.sector8[m_te]
    te_pos = te_ybin == 1
    te_neg = te_ybin == 0

    auroc_i8 = float(_roc_auc_binary(te_ybin, te_out_i8["bin"]))
    th_key = "shape_max95_Mval" if "shape_max95_Mval" in thresholds else "val_th_95"
    th_val = float(thresholds[th_key])
    diag = evaluate_threshold_diagnostics(
        te_out_i8["bin"][te_pos],
        te_out_i8["bin"][te_neg],
        th_val,
        neg_shape_ids=ds.subject_id[m_te][te_neg],
    )

    pred_s8 = np.argmax(te_out_i8["s8"], axis=1)
    s8_acc = float(np.mean(pred_s8[te_pos] == te_s8[te_pos])) if np.any(te_pos) else 0.0
    s8_pm1 = (
        float(np.mean(np.minimum((pred_s8[te_pos] - te_s8[te_pos]) % 8, (te_s8[te_pos] - pred_s8[te_pos]) % 8) <= 1))
        if np.any(te_pos)
        else 0.0
    )

    pred_xy_mm = te_out_i8["xy"] * xy_scale_mm + np.array([cx_ref, cy_ref])
    pe_mm = (
        float(np.median(np.linalg.norm(pred_xy_mm[te_pos] - ds.lesion_xyz_r[m_te][te_pos, :2], axis=1)))
        if np.any(te_pos)
        else 0.0
    )

    # Zero-input & white-noise FPR audit (per fb7e09e)
    noise_std = float(np.std(R_all[m_va][va_null])) if np.any(va_null) else 1e-4
    wn_audit = audit_zero_and_white_noise_fpr(
        model,
        thresholds={"cal_th": th_val},
        noise_std=max(noise_std, 1e-6),
        n_samples=100,
        use_int8_sim=True,
        seed=seed,
    )
    footprint = model.estimate_int8_bytes_and_macs()

    metrics: Dict[str, Any] = {
        "mode": ds.mode,
        "protocol": ds.protocol,
        "provenance": ds.provenance,
        "n_train": int(np.sum(m_tr)),
        "n_val": int(np.sum(m_va)),
        "n_test_unseen": int(np.sum(m_te)),
        "pperp_rank": int(U_nuis.shape[1]),
        "energy_floor": energy_floor,
        "test_auroc_int8_sim": auroc_i8,
        "test_recall_at_cal_th": float(diag["recall"]),
        "test_spec_at_cal_th": float(diag["spec"]),
        "test_sector8_acc": s8_acc,
        "test_sector8_pm1_acc": s8_pm1,
        "test_pe_median_mm": pe_mm,
        "wn_audit_prob_zero": float(wn_audit["prob_zero"]),
        "wn_audit_fpr": float(wn_audit["white_noise_fpr"]["cal_th"]),
        "wn_audit_flagged": bool(wn_audit["flagged"]),
        "int8_bytes_est": int(footprint["est_int8_bytes_4head"]),
        "macs_est": int(footprint["macs_4head_worst"]),
        "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
    }

    return MultiModeArtifacts(
        mode=ds.mode,
        protocol=ds.protocol,
        model=model,
        U_nuis=U_nuis,
        energy_floor=energy_floor,
        thresholds=thresholds,
        xy_scale_mm=xy_scale_mm,
        metrics=metrics,
        test_indices=np.where(m_te)[0],
        test_preds_int8=te_out_i8,
    )
