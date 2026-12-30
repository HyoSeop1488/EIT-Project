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
from src.features import calibrate_ci_complex, compute_rho_perp_2d
from src.protocols import build_protocol_pairs
from src.robust_pperp import to_real

_RING_REL_ORDER_PROTOCOLS: Tuple[str, ...] = ("opp_unique_d8", "skip5_d6")


def build_std_to_rel_perm(protocol: str, n_el: int = 16) -> np.ndarray:
    """Return index permutation `perm` mapping `std` (`rel_order=False`) to `rel_order=True`.

    Explicitly asserts row-by-row equality `pairs_std[perm] == pairs_rel`.
    """
    pairs_std = build_protocol_pairs(protocol, n_el=n_el, rel_order=False)
    pairs_rel = build_protocol_pairs(protocol, n_el=n_el, rel_order=True)
    if pairs_std.shape != pairs_rel.shape:
        raise ValueError(f"Protocol pair shape mismatch: std={pairs_std.shape}, rel={pairs_rel.shape}")
    lookup: Dict[Tuple[int, int, int, int], int] = {}
    for idx, row in enumerate(pairs_std):
        key = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
        if key in lookup:
            raise ValueError(f"Duplicate protocol pair {key} in {protocol!r} std order")
        lookup[key] = idx
    try:
        perm = np.array(
            [lookup[(int(r[0]), int(r[1]), int(r[2]), int(r[3]))] for r in pairs_rel],
            dtype=np.int64,
        )
    except KeyError as exc:
        raise ValueError(f"rel_order pair {exc} missing from std order for {protocol!r}") from exc
    if not np.array_equal(pairs_std[perm], pairs_rel):
        raise ValueError(f"std->rel permutation check failed for protocol={protocol!r}, n_el={n_el}")
    return perm


def reorder_std_to_rel_if_needed(
    X: np.ndarray,
    *,
    protocol: str,
    sensor_type: str = "ring_g2a",
    n_el: int = 16,
    input_rel_order: bool = False,
) -> np.ndarray:
    """Reorder `std`-ordered `ring_g2a` channels into `rel_order=True` before `make_ring_tensor`.

    - Never applies circular `rel_order` reordering to `planar_4x4` or non-ring sensors.
    - Set `input_rel_order=True` when the input is already in `rel_order` to prevent double-reordering.
    - Supports both complex `(..., M)` and real-stacked `[Re(M); Im(M)]` `(..., 2*M)` arrays.
    - Mathematically commutes with `fit_train_null_pperp` / `apply_pperp_real` because the
      block-diagonal permutation `diag(P, P)` is orthogonal (leaves singular values invariant);
      reordering before `fit_train_null_pperp` keeps `U_nuis` and `X_ring` in one coordinate basis.
    """
    if not isinstance(input_rel_order, (bool, np.bool_)):
        raise ValueError(f"input_rel_order must be a bool, got {input_rel_order!r}")
    arr = np.asarray(X)
    if arr.ndim < 1:
        raise ValueError(f"X must be at least 1D, got shape {arr.shape}")
    if bool(input_rel_order) or sensor_type != "ring_g2a" or protocol not in _RING_REL_ORDER_PROTOCOLS:
        return arr.copy()

    perm = build_std_to_rel_perm(protocol, n_el=n_el)
    m_ch = int(perm.size)
    last_dim = int(arr.shape[-1])
    if last_dim == m_ch:
        return arr[..., perm].copy()
    if last_dim == 2 * m_ch and not np.iscomplexobj(arr):
        re = arr[..., :m_ch][..., perm]
        im = arr[..., m_ch:][..., perm]
        return np.concatenate([re, im], axis=-1).copy()
    raise ValueError(
        f"Expected trailing dim {m_ch} (complex/single) or {2 * m_ch} (real-stacked [Re; Im]) "
        f"for protocol={protocol!r}, got shape {arr.shape} (dtype={arr.dtype})"
    )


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


def compute_calibrated_fd_features(
    ds: Gate0Dataset,
    *,
    ci_clip_abs: Optional[float] = None,
) -> np.ndarray:
    """Compute per-subject `c_i`-calibrated real-stacked `[Re; Im]` fdEIT features `(N, 2M)`.

    When `ci_clip_abs` is provided (opt-in, e.g., `1.2`), applies bounded channel gain
    `w_i = min(1.0, ci_clip_abs / max(|c_i|, 1e-30))` to suppress zero-crossing `|c_i|` spikes.
    Default `None` preserves legacy behavior identically.
    """
    if ci_clip_abs is not None:
        if isinstance(ci_clip_abs, (bool, np.bool_)) or not np.isfinite(float(ci_clip_abs)) or float(ci_clip_abs) <= 0.0:
            raise ValueError(f"ci_clip_abs must be finite and > 0 when set, got {ci_clip_abs!r}")
        clip_v = float(ci_clip_abs)
    else:
        clip_v = None

    N, M = ds.V_10k.shape
    out = np.zeros((N, 2 * M), dtype=np.float64)
    for i in range(N):
        sid = int(ds.subject_id[i])
        v1h = ds.V_ref_10k[sid]
        v2h = ds.V_ref_100k[sid]
        cal = calibrate_ci_complex(ds.V_10k[i], ds.V_100k[i], v1h, v2h)
        ddv = cal["ddv_fd_c"]
        if clip_v is not None:
            wi = np.minimum(1.0, clip_v / np.maximum(np.abs(cal["c_i"]), 1e-30))
            ddv = wi * ddv
        norm2 = max(float(np.linalg.norm(v2h)), 1e-30)
        out[i] = to_real(ddv / norm2)
    return out


def compute_dataset_rho_perp_2d(
    ds: Gate0Dataset,
    *,
    clip_abs: float = 1.2,
    rho_clip: float = 5.0,
) -> np.ndarray:
    """Compute per-sample `[Re(rho_perp), Im(rho_perp)]` `(N, 2)` across a `Gate0Dataset`."""
    N = ds.V_10k.shape[0]
    out = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        sid = int(ds.subject_id[i])
        out[i] = compute_rho_perp_2d(
            ds.V_10k[i],
            ds.V_100k[i],
            ds.V_ref_10k[sid],
            ds.V_ref_100k[sid],
            clip_abs=clip_abs,
            rho_clip=rho_clip,
        )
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
    *,
    input_rel_order: bool = False,
) -> Dict[str, np.ndarray]:
    """Lapis 3 Hook: export aligned `(X_ring, mask_3d, anatomy_slice)` for Deep Learning."""
    X_raw = reorder_std_to_rel_if_needed(
        compute_calibrated_fd_features(ds)[split_mask],
        protocol=ds.protocol,
        sensor_type=ds.sensor_type,
        input_rel_order=input_rel_order,
    )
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
    w_2cls: float = 0.6,
    input_rel_order: bool = False,
    ci_clip_abs: Optional[float] = None,
    use_rho_perp: bool = False,
    rho_clip: float = 5.0,
    seed: int = 42,
) -> MultiModeArtifacts:
    """Run Lapis 1 + Lapis 2 end-to-end on a Gate 0 dataset with strictly disjoint subjects."""
    if not isinstance(use_rho_perp, (bool, np.bool_)):
        raise ValueError(f"use_rho_perp must be a bool, got {use_rho_perp!r}")
    use_rho = bool(use_rho_perp)
    splits = split_disjoint_subjects(
        ds.subject_id,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        test_subjects=test_subjects,
    )
    m_tr, m_va, m_te = splits["train"], splits["val"], splits["test"]

    # Lapis 1: c_i calibration + std->rel_order alignment (ring_g2a only) + train-only P_perp
    X_all = reorder_std_to_rel_if_needed(
        compute_calibrated_fd_features(ds, ci_clip_abs=ci_clip_abs),
        protocol=ds.protocol,
        sensor_type=ds.sensor_type,
        input_rel_order=input_rel_order,
    )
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

    # Wire 2-class pathology head when available (-1 disables 2-cls loss cleanly)
    if ds.label_2cls is not None:
        y_2cls_all = np.asarray(ds.label_2cls, dtype=np.int64)
        has_2cls_tr = bool(np.any((ds.label_bin[m_tr] == 1) & (y_2cls_all[m_tr] >= 0)))
    else:
        y_2cls_all = np.full(ds.n_samples, -1, dtype=np.int64)
        has_2cls_tr = False
    eff_w_2cls = float(w_2cls) if has_2cls_tr else 0.0

    # Optional rho_perp side-channel strictly for the 2-class head (train-positive scaler only)
    ex_tr = ex_va = ex_te = None
    extra_2cls_dim = 0
    if use_rho and has_2cls_tr:
        rho_all = compute_dataset_rho_perp_2d(
            ds,
            clip_abs=1.2 if ci_clip_abs is None else float(ci_clip_abs),
            rho_clip=rho_clip,
        )
        tr_p_mask = m_tr & (ds.label_bin == 1)
        rho_mu = rho_all[tr_p_mask].mean(axis=0, keepdims=True)
        rho_sd = np.maximum(rho_all[tr_p_mask].std(axis=0, keepdims=True), 1e-6)
        rho_s = (rho_all - rho_mu) / rho_sd
        ex_tr, ex_va, ex_te = rho_s[m_tr], rho_s[m_va], rho_s[m_te]
        extra_2cls_dim = 2

    # Lapis 2: TinyML SharedEquivCircCNN (CircCNN_shared_H8)
    model = SharedEquivCircCNN(
        C_in=int(R_all.shape[2]),
        hidden_ch=hidden_ch,
        include_xy=True,
        extra_2cls_dim=extra_2cls_dim,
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
        w_2cls=eff_w_2cls,
        seed=seed,
        X_extra_tr=ex_tr,
        X_extra_va=ex_va,
    )

    # Threshold calibration strictly on validation nulls
    va_out_i8 = model.forward_int8_sim(R_all[m_va], X_extra=ex_va)
    va_null = ds.label_bin[m_va] == 0
    thresholds = fit_null_thresholds(
        va_out_i8["bin"][va_null],
        ds.subject_id[m_va][va_null],
        alpha=0.05,
    )

    # Unseen OOD test evaluation (SIMULATED_INT8_EVAL)
    te_out_i8 = model.forward_int8_sim(R_all[m_te], X_extra=ex_te)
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

    # Balanced 2-class accuracy on positive test samples (forward_int8_sim returns sigmoid probs)
    te_2cls_bal: Optional[float] = None
    if has_2cls_tr and np.any(te_pos):
        y2_te = y_2cls_all[m_te][te_pos]
        valid2 = y2_te >= 0
        if np.any(valid2):
            y2_v = y2_te[valid2]
            if np.any(y2_v == 0) and np.any(y2_v == 1):
                p2_v = (te_out_i8["2cls"][te_pos][valid2] >= 0.5).astype(np.int64)
                r0 = float(np.mean(p2_v[y2_v == 0] == 0))
                r1 = float(np.mean(p2_v[y2_v == 1] == 1))
                te_2cls_bal = 0.5 * (r0 + r1)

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
        "test_bal2_int8_sim": te_2cls_bal,
        "w_2cls_used": eff_w_2cls,
        "ci_clip_abs": None if ci_clip_abs is None else float(ci_clip_abs),
        "use_rho_perp": bool(extra_2cls_dim > 0),
        "feature_contract": (
            "DUAL_FD_PLUS_ALPHA_V2_RES" if extra_2cls_dim > 0 else "PURE_FDEIT"
        ),
        "extra_scaler_bytes_fp32": 16 if extra_2cls_dim > 0 else 0,
        "input_rel_order": bool(input_rel_order),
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
