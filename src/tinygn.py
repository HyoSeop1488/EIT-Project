"""TinyGN (unclipped Tikhonov/NOSER + polar grid + SVD + simulated int8) & pure-NumPy CircCNN_tiny.

SCOPE LABELS:
  - Byte estimates are `ESTIMATED_INT8_BYTES` (analytical layout, NOT measured MCU Flash/SRAM).
  - Quantized evaluations are `SIMULATED_INT8_EVAL` (`int32` accumulator in NumPy).
  - Timings are `DESKTOP_CPU_TIMING_ONLY` (NOT physical MCU latency).
"""

from __future__ import annotations

import numbers
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ESTIMATED_INT8_BYTES_TAG = "ESTIMATED_INT8_BYTES"
SIMULATED_INT8_EVAL_TAG = "SIMULATED_INT8_EVAL"
DESKTOP_CPU_TIMING_TAG = "DESKTOP_CPU_TIMING_ONLY"

# Sector-pair indices for 16-electrode rings matching 8 CCW sectors s=0..7 ([0,45)..[315,360))
SECTOR_PAIRS_CW16 = np.array([[(16 - 2 * s) % 16, (15 - 2 * s) % 16] for s in range(8)], dtype=np.int32)
SECTOR_PAIRS_CCW16 = np.arange(16, dtype=np.int32).reshape(8, 2)


def _quant_sym_int8_last(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel int8 quantization along final axis."""
    W2 = W.reshape(-1, W.shape[-1])
    mx = np.max(np.abs(W2), axis=0)
    scales = np.where(mx > 0, mx / 127.0, 1.0).astype(np.float32)
    Wq = np.clip(np.round(W2 / scales[None, :]), -127, 127).astype(np.int8).reshape(W.shape)
    return Wq, scales


def _quant_sym_int8_tensor(x: np.ndarray) -> Tuple[np.ndarray, np.float32]:
    mx = float(np.max(np.abs(x)))
    s = mx / 127.0 if mx > 0 else 1.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int8), np.float32(s)


def centroid_from_ds(
    ds_abs: np.ndarray,
    xy_norm: np.ndarray,
    thresh_frac: float = 0.5,
    power: float = 2.0,
) -> np.ndarray:
    """Estimate normalized `(N_samp, 2)` centroid from `ds_abs` `(N_pts, N_samp) >= 0`."""
    mx = np.max(ds_abs, axis=0, keepdims=True)
    mx = np.where(mx > 0.0, mx, 1.0)
    w = np.where(ds_abs >= thresh_frac * mx, ds_abs**power, 0.0)
    w_sum = np.sum(w, axis=0)
    bad = w_sum <= 0.0
    if np.any(bad):
        idx = np.argmax(ds_abs[:, bad], axis=0)
        w[:, bad] = 0.0
        w[idx, bad] = 1.0
        w_sum[bad] = 1.0
    w_norm = w / w_sum[None, :]
    return np.stack([xy_norm[:, 0] @ w_norm, xy_norm[:, 1] @ w_norm], axis=1)


def _validate_scol_args(
    n_cols: int,
    s_col_ref: np.ndarray | None,
    s_col_floor_frac: float,
) -> Tuple[np.ndarray | None, float]:
    """Validate optional column-sensitivity reference vector and median floor fraction."""
    if isinstance(s_col_floor_frac, (bool, np.bool_)) or not isinstance(s_col_floor_frac, numbers.Real):
        raise ValueError(f"s_col_floor_frac must be a real number >= 0.0, got {s_col_floor_frac!r}")
    floor_frac = float(s_col_floor_frac)
    if not np.isfinite(floor_frac) or floor_frac < 0.0:
        raise ValueError(f"s_col_floor_frac must be finite and >= 0.0, got {s_col_floor_frac!r}")

    if s_col_ref is None:
        return None, floor_frac

    s_ref_raw = np.asarray(s_col_ref)
    if s_ref_raw.dtype == np.bool_ or np.iscomplexobj(s_ref_raw):
        raise ValueError(f"s_col_ref must be real numeric, got dtype {s_ref_raw.dtype}")
    try:
        s_ref = s_ref_raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("s_col_ref must be convertible to float64") from exc
    if s_ref.shape != (n_cols,):
        raise ValueError(f"s_col_ref must have shape ({n_cols},), got {s_ref.shape}")
    if not np.all(np.isfinite(s_ref)):
        raise ValueError("s_col_ref must contain only finite values")
    if np.any(s_ref < 0.0):
        raise ValueError("s_col_ref must be non-negative")
    return s_ref, floor_frac


def build_weighted_tikh_svd(
    J: np.ndarray,
    p: float = 0.0,
    s_col_ref: np.ndarray | None = None,
    s_col_floor_frac: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute SVD of column-weighted Jacobian `J_w = J @ diag(s_safe^-p)` (NOSER exponent `p`).

    Column-sensitivity stabilization:
      - Default (`s_col_ref=None, s_col_floor_frac=0.0`): uses `s_base = ||J||_col` verbatim
        (bit-identical to pre-guard behavior).
      - `s_col_ref`: optional `(J.shape[1],)` non-negative finite unmasked baseline column-norm
        vector. When supplied, freezes `s_base = s_col_ref` (matching Poin 4B's
        `masked_e0_NOSER_frozen_scol`, and identical to `max(s_cur, s_col_ref)` for any strict
        row-masked subset `J[mask]`).
      - `s_col_floor_frac`: optional finite float `>= 0.0`. When `> 0.0`, clamps
        `s_eff = max(s_base, s_col_floor_frac * median(s_base))`, guarding near-zero columns
        even when `s_col_ref` is not passed.
      - Zero entries remaining in `s_eff` are replaced with `1.0` in `s_safe` before raising
        to `-p`.

    Why masked `NOSER` (`p > 0`) needs `s_col_ref` or `p=0.0`:
      - Poin 4A (`KIT4 full_1264`): hard `e0` masking dropped `s_col` `63x` beneath `e0`,
        amplifying un-floored `NOSER p=0.50` by `116x` at that blind-spot node.
      - Poin 4B (`Nolte 14833292`): `frozen_scol` under `e0` masking (`156/208`) improved
        L-curve `S8` to `0.750` and held blind-spot row gain at `0.04x` (`0.0419x`) vs
        `0.63x` un-floored.

    Operating-regime note for downstream `TinyGN` `k=12` SVD compression:
      - Reliable only in damped regimes (`lam_rel >= 10`: `KIT4`/`KIT5` `cos=0.940-0.997`,
        `Nolte 14833292` `cos=0.961-0.992`). At sharp flat-spectrum L-curve values
        (`lam_rel < 1`), rank-12 truncation degrades severely (`KIT4 full @ 0.01`: `cos=0.177`,
        `Nolte @ <=1.0`: `cos=0.638-0.907`).
    """
    s_ref, floor_frac = _validate_scol_args(J.shape[1], s_col_ref, s_col_floor_frac)
    s_base = np.linalg.norm(J, axis=0) if s_ref is None else s_ref
    if floor_frac > 0.0:
        s_floor = floor_frac * float(np.median(s_base))
        s_eff = np.maximum(s_base, s_floor)
    else:
        s_eff = s_base
    s_safe = np.where(s_eff > 0.0, s_eff, 1.0)
    scale = s_safe ** (-float(p))
    Jw = J * scale[None, :]
    U, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
    tr_mean = float(np.sum(sv**2) / J.shape[0])
    return U, sv, Vt, scale, tr_mean


def projector_from_svd(
    U: np.ndarray,
    sv: np.ndarray,
    Vt: np.ndarray,
    scale: np.ndarray,
    tr_mean: float,
    lam_rel: float,
) -> np.ndarray:
    """Return unclipped Tikhonov/NOSER projector `R_w` of shape `(N_roi, M)`.

    NOTE: `lam_rel` is intentionally NOT capped at 0.5 (on 4-layer CEM heads interior optima
    lie around `10–500`).
    """
    if lam_rel < 0.0:
        raise ValueError(f"lam_rel must be >= 0, got {lam_rel}")
    lam = float(lam_rel) * tr_mean
    filt = sv / (sv**2 + lam)
    return (scale[:, None] * (Vt.T * filt[None, :])) @ U.T


def build_gn_projector(
    J: np.ndarray,
    lam_rel: float,
    p: float = 0.0,
    s_col_ref: np.ndarray | None = None,
    s_col_floor_frac: float = 0.0,
) -> np.ndarray:
    """Convenience one-step `GN_Tikhonov_abs` projector builder (unclipped `lam_rel`).

    Passes `s_col_ref` and `s_col_floor_frac` through to `build_weighted_tikh_svd`; see its
    docstring for masked-`NOSER` blind-spot stabilization and `TinyGN` `k=12` `lam_rel >= 10`
    operating-regime notes.
    """
    U, sv, Vt, scale, tr_mean = build_weighted_tikh_svd(
        J, p=p, s_col_ref=s_col_ref, s_col_floor_frac=s_col_floor_frac
    )
    return projector_from_svd(U, sv, Vt, scale, tr_mean, lam_rel=lam_rel)


def gcv_and_lcurve(
    U: np.ndarray,
    sv: np.ndarray,
    tr_mean: float,
    dV: np.ndarray,
    lam_grid: np.ndarray,
) -> Tuple[float, float]:
    """Compute median GCV and L-curve max-curvature `lambda_rel` across frames in `dV`."""
    M = dV.shape[1]
    C2 = (dV @ U) ** 2
    sv2 = sv**2

    gcv_vals = np.empty((dV.shape[0], len(lam_grid)), dtype=np.float64)
    res_norm = np.empty_like(gcv_vals)
    sol_norm = np.empty_like(gcv_vals)
    for j, lr in enumerate(lam_grid):
        lam = float(lr) * tr_mean
        denom = sv2 + lam
        res2 = C2 @ ((lam / denom) ** 2)
        sol2 = C2 @ (sv2 / (denom**2))
        df = float(np.sum(sv2 / denom))
        gcv_vals[:, j] = res2 / max((M - df) ** 2, 1e-12)
        res_norm[:, j] = np.sqrt(np.maximum(res2, 1e-30))
        sol_norm[:, j] = np.sqrt(np.maximum(sol2, 1e-30))

    gcv_lam_med = float(np.median(lam_grid[np.argmin(gcv_vals, axis=1)]))
    log_r = np.log(res_norm)
    log_x = np.log(sol_norm)
    log_lam = np.log(lam_grid)
    l_idx = np.zeros(dV.shape[0], dtype=int)
    for i in range(dV.shape[0]):
        d1x = np.gradient(log_r[i], log_lam)
        d1y = np.gradient(log_x[i], log_lam)
        d2x = np.gradient(d1x, log_lam)
        d2y = np.gradient(d1y, log_lam)
        curv = (d1x * d2y - d1y * d2x) / ((d1x**2 + d1y**2) ** 1.5 + 1e-30)
        curv[:2] = -1e30
        curv[-2:] = -1e30
        l_idx[i] = int(np.argmax(curv))
    l_lam_med = float(np.median(lam_grid[l_idx]))
    return gcv_lam_med, l_lam_med


def build_polar_grid_projector(
    xy_norm: np.ndarray,
    area: np.ndarray,
    r_brain: float,
    n_r: int,
    n_th: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build equal-area polar ROI projection matrix `P (G, N_roi)` and coords `xy_g (G, 2)`."""
    xy = np.asarray(xy_norm, dtype=np.float64)
    ar = np.asarray(area, dtype=np.float64)
    rn = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    th = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)

    r_edges = r_brain * np.sqrt(np.linspace(0.0, 1.0, n_r + 1))
    ir = np.clip(np.searchsorted(r_edges, rn, side="right") - 1, 0, n_r - 1)
    ith = np.clip(np.floor(th / (2.0 * np.pi / n_th)).astype(int), 0, n_th - 1)
    cell_id = ir * n_th + ith

    G = n_r * n_th
    P = np.zeros((G, xy.shape[0]), dtype=np.float64)
    xy_g = np.zeros((G, 2), dtype=np.float64)
    for g in range(G):
        m = cell_id == g
        if np.any(m):
            a_sum = float(np.sum(ar[m]))
            P[g, m] = ar[m] / a_sum
            xy_g[g] = (ar[m] @ xy[m]) / a_sum
        else:
            ri = g // n_th
            ti = g % n_th
            rc = 0.5 * (r_edges[ri] + r_edges[ri + 1])
            tc = (ti + 0.5) * (2.0 * np.pi / n_th)
            xy_g[g] = [rc * np.cos(tc), rc * np.sin(tc)]
            d2 = np.sum((xy - xy_g[g]) ** 2, axis=1)
            P[g, int(np.argmin(d2))] = 1.0
    return P, xy_g


def build_polar_grid_projector_from_mesh(
    mesh: Any,
    roi_mask: np.ndarray,
    r_brain: float,
    n_r: int,
    n_th: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper extracting normalized ROI coordinates and areas from a `CEMMesh`."""
    xy = np.stack(
        [mesh.tri_centroid[roi_mask, 0] / mesh.a, mesh.tri_centroid[roi_mask, 1] / mesh.b],
        axis=1,
    )
    return build_polar_grid_projector(xy, mesh.tri_area[roi_mask], r_brain=r_brain, n_r=n_r, n_th=n_th)


def compress_projector_svd(R_mat: np.ndarray, rank: int) -> Tuple[np.ndarray, np.ndarray]:
    """Factor `R_mat (G, M)` into rank-`k` `(U_f (G, k), V_f (k, M))` with symmetric `sqrt(S)`."""
    k = int(rank)
    if k < 1 or k > min(R_mat.shape):
        raise ValueError(f"rank={k} out of range [1, {min(R_mat.shape)}]")
    U, S, Vt = np.linalg.svd(R_mat, full_matrices=False)
    sq = np.sqrt(S[:k])
    return U[:, :k] * sq[None, :], sq[:, None] * Vt[:k, :]


def eval_direct_int8_sim(
    R_mat: np.ndarray,
    dV: np.ndarray,
    xy_norm: np.ndarray,
    th: float,
    power: float = 2.0,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Simulate per-row symmetric `int8` direct `R_mat @ dV` (`ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`)."""
    G, M = R_mat.shape
    mx = np.max(np.abs(R_mat), axis=1)
    sW = np.where(mx > 0.0, mx / 127.0, 1.0).astype(np.float32)
    Wq = np.clip(np.round(R_mat / sW[:, None]), -127, 127).astype(np.int8)
    xy_f32 = xy_norm.astype(np.float32)

    N = dV.shape[0]
    ds_all = np.empty((G, N), dtype=np.float32)
    t0 = time.perf_counter()
    for n in range(N):
        xq, sA = _quant_sym_int8_tensor(dV[n].astype(np.float32))
        acc = Wq.astype(np.int32) @ xq.astype(np.int32)
        ds_all[:, n] = np.abs(acc.astype(np.float32) * (sW * sA))
    pred = centroid_from_ds(ds_all.astype(np.float64), xy_f32.astype(np.float64), thresh_frac=th, power=power)
    ms_per_frame = 1e3 * (time.perf_counter() - t0) / max(N, 1)
    info: Dict[str, Any] = {
        "weights_bytes": int(G * M),
        "scales_bytes": int(4 * G),
        "coords_bytes": int(8 * G),
        "header_bytes": 4,
        "total_bytes": int(G * M + 12 * G + 4),
        "macs": int(G * M),
        "byte_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
        "timing_scope": DESKTOP_CPU_TIMING_TAG,
    }
    return pred, ms_per_frame, info


def eval_svd_int8_sim(
    U_f: np.ndarray,
    V_f: np.ndarray,
    dV: np.ndarray,
    xy_norm: np.ndarray,
    th: float,
    power: float = 2.0,
) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Simulate `int8` SVD low-rank matvec: `h = V_f @ dV`, `ds = |U_f @ h|`."""
    G, k = U_f.shape
    M = V_f.shape[1]
    mx_v = np.max(np.abs(V_f), axis=1)
    sV = np.where(mx_v > 0.0, mx_v / 127.0, 1.0).astype(np.float32)
    Vq = np.clip(np.round(V_f / sV[:, None]), -127, 127).astype(np.int8)

    mx_u = np.max(np.abs(U_f), axis=0)
    sU = np.where(mx_u > 0.0, mx_u / 127.0, 1.0).astype(np.float32)
    Uq = np.clip(np.round(U_f / sU[None, :]), -127, 127).astype(np.int8)
    xy_f32 = xy_norm.astype(np.float32)

    N = dV.shape[0]
    ds_all = np.empty((G, N), dtype=np.float32)
    t0 = time.perf_counter()
    for n in range(N):
        xq, sA = _quant_sym_int8_tensor(dV[n].astype(np.float32))
        h = (Vq.astype(np.int32) @ xq.astype(np.int32)).astype(np.float32) * (sV * sA)
        hq, sH = _quant_sym_int8_tensor(h * sU)
        acc = Uq.astype(np.int32) @ hq.astype(np.int32)
        ds_all[:, n] = np.abs(acc.astype(np.float32) * sH)
    pred = centroid_from_ds(ds_all.astype(np.float64), xy_f32.astype(np.float64), thresh_frac=th, power=power)
    ms_per_frame = 1e3 * (time.perf_counter() - t0) / max(N, 1)
    info: Dict[str, Any] = {
        "weights_bytes": int(k * (G + M)),
        "scales_bytes": int(8 * k),
        "coords_bytes": int(8 * G),
        "header_bytes": 4,
        "total_bytes": int(k * (G + M) + 8 * k + 8 * G + 4),
        "macs": int(k * (G + M)),
        "byte_scope": ESTIMATED_INT8_BYTES_TAG,
        "eval_scope": SIMULATED_INT8_EVAL_TAG,
        "timing_scope": DESKTOP_CPU_TIMING_TAG,
    }
    return pred, ms_per_frame, info


def _circ_pad_1d(X: np.ndarray, pad: int) -> np.ndarray:
    if pad == 0:
        return X
    return np.concatenate([X[:, -pad:, :], X, X[:, :pad, :]], axis=1)


def _conv1d_circ_fwd(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = W.shape[0]
    pad = k // 2
    Xp = _circ_pad_1d(X, pad)
    L = X.shape[1]
    cols = np.concatenate([Xp[:, i : i + L, :] for i in range(k)], axis=2)
    out = cols @ W.reshape(k * W.shape[1], W.shape[2]) + b
    return out, cols


def _conv1d_circ_bwd(
    dOut: np.ndarray,
    cols: np.ndarray,
    W: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, C_in, C_out = W.shape
    pad = k // 2
    B = dOut.shape[0]
    dOut2 = dOut.reshape(B * L, C_out)
    cols2 = cols.reshape(B * L, k * C_in)
    dW = (cols2.T @ dOut2).reshape(k, C_in, C_out)
    db = dOut2.sum(axis=0)
    dcols = (dOut2 @ W.reshape(k * C_in, C_out).T).reshape(B, L, k, C_in)

    dXp = np.zeros((B, L + 2 * pad, C_in), dtype=dOut.dtype)
    for i in range(k):
        dXp[:, i : i + L, :] += dcols[:, :, i, :]
    dX = dXp[:, pad : pad + L, :].copy()
    if pad > 0:
        dX[:, -pad:, :] += dXp[:, :pad, :]
        dX[:, :pad, :] += dXp[:, pad + L :, :]
    return dX, dW, db


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def compute_circcnn_footprint(
    C_in: int,
    H1: int = 12,
    H2: int = 12,
    Hh: int = 12,
    k: int = 3,
    L: int = 16,
) -> Dict[str, Any]:
    """Exact params, MACs/frame, fp32 bytes, and `ESTIMATED_INT8_BYTES` for `TinyCircular1DCNN`."""
    p_c1 = k * C_in * H1 + H1
    p_c2 = k * H1 * H2 + H2
    p_h1 = (2 * H2) * Hh + Hh
    p_h2 = Hh + 1

    m_c1 = L * k * C_in * H1
    m_c2 = L * k * H1 * H2
    m_h_bin = (2 * H2) * Hh + Hh
    m_h_s8 = 8 * m_h_bin

    n_w = k * C_in * H1 + k * H1 * H2 + (2 * H2) * Hh + Hh
    n_b = H1 + H2 + Hh + 1
    est_int8 = n_w + 8 * n_b + 4
    n_params = p_c1 + p_c2 + p_h1 + p_h2
    return {
        "n_params": int(n_params),
        "n_weights": int(n_w),
        "n_biases": int(n_b),
        "macs_binary": int(m_c1 + m_c2 + m_h_bin),
        "macs_sector8": int(m_c1 + m_c2 + m_h_s8),
        "flash_fp32_bytes": int(n_params * 4 + 4),
        "est_int8_bytes": int(est_int8),
        "byte_scope": ESTIMATED_INT8_BYTES_TAG,
    }


class TinyCircular1DCNN:
    """Pure-NumPy Circular-1D-CNN with analytic backprop, Adam, and simulated `int8` inference."""

    def __init__(
        self,
        C_in: int,
        task: str,
        H1: int = 12,
        H2: int = 12,
        Hh: int = 12,
        k: int = 3,
        sector_pair_indices: np.ndarray | None = None,
        seed: int = 42,
    ) -> None:
        if task not in ("binary", "sector8"):
            raise ValueError(f"task must be 'binary' or 'sector8', got {task!r}")
        self.C_in = int(C_in)
        self.task = task
        self.H1 = int(H1)
        self.H2 = int(H2)
        self.Hh = int(Hh)
        self.k = int(k)
        self.input_scale = 1.0
        if sector_pair_indices is None:
            self.sector_pairs = SECTOR_PAIRS_CCW16.copy()
        else:
            self.sector_pairs = np.asarray(sector_pair_indices, dtype=np.int32)
            if self.sector_pairs.shape != (8, 2):
                raise ValueError(f"sector_pair_indices must be (8, 2), got {self.sector_pairs.shape}")

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (k * C_in)), size=(k, C_in, H1)),
            "b1": np.zeros(H1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (k * H1)), size=(k, H1, H2)),
            "b2": np.zeros(H2, dtype=np.float64),
            "Wh1": rng.normal(0.0, np.sqrt(2.0 / (2 * H2)), size=(2 * H2, Hh)),
            "bh1": np.zeros(Hh, dtype=np.float64),
            "Wh2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, 1)),
            "bh2": np.zeros(1, dtype=np.float64),
        }

    def footprint(self) -> Dict[str, Any]:
        return compute_circcnn_footprint(self.C_in, self.H1, self.H2, self.Hh, self.k, 16)

    def forward_cache(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        B = X.shape[0]
        z1, cols1 = _conv1d_circ_fwd(X, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _conv1d_circ_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)

        if self.task == "binary":
            p_mean = a2.mean(axis=1)
            idx_max = np.argmax(a2, axis=1)
            p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
            feat = np.concatenate([p_mean, p_max], axis=1)
            zh = feat @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            logits = (ah @ self.params["Wh2"] + self.params["bh2"])[:, 0]
            cache = {
                "X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2,
                "idx_max": idx_max, "feat": feat, "zh": zh, "ah": ah,
            }
        else:
            p0 = a2[:, self.sector_pairs[:, 0], :]
            p1 = a2[:, self.sector_pairs[:, 1], :]
            f2 = np.concatenate([p0, p1], axis=2).reshape(B * 8, 2 * self.H2)
            zh = f2 @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            logits = (ah @ self.params["Wh2"] + self.params["bh2"]).reshape(B, 8)
            cache = {
                "X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2,
                "feat": f2, "zh": zh, "ah": ah,
            }
        return logits, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        weight_decay: float = 1e-4,
        pos_weight: float = 1.0,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        B = X.shape[0]
        logits, c = self.forward_cache(X)

        if self.task == "binary":
            yt = y.astype(np.float64)
            p = _sigmoid(logits)
            w = np.where(yt > 0.5, pos_weight, 1.0)
            loss = float(np.mean(w * (np.logaddexp(0.0, logits) - yt * logits)))
            dlogits = (w * (p - yt) / B)[:, None]
            dah = dlogits @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ dlogits
            dbh2 = dlogits.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            dfeat = dzh @ self.params["Wh1"].T
            da2 = np.broadcast_to((dfeat[:, : self.H2] / 16.0)[:, None, :], (B, 16, self.H2)).copy()
            b_idx = np.arange(B)[:, None]
            c_idx = np.arange(self.H2)[None, :]
            np.add.at(da2, (b_idx, c["idx_max"], c_idx), dfeat[:, self.H2 :])
        else:
            probs = _softmax(logits)
            yi = y.astype(int)
            loss = float(-np.mean(np.log(np.clip(probs[np.arange(B), yi], 1e-12, 1.0))))
            dlogits = probs.copy()
            dlogits[np.arange(B), yi] -= 1.0
            dlogits = (dlogits / B).reshape(B * 8, 1)
            dah = dlogits @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ dlogits
            dbh2 = dlogits.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            dfeat = (dzh @ self.params["Wh1"].T).reshape(B, 8, 2 * self.H2)
            da2 = np.zeros((B, 16, self.H2), dtype=np.float64)
            np.add.at(da2, (slice(None), self.sector_pairs[:, 0], slice(None)), dfeat[:, :, : self.H2])
            np.add.at(da2, (slice(None), self.sector_pairs[:, 1], slice(None)), dfeat[:, :, self.H2 :])

        dz2 = da2 * (c["z2"] > 0.0)
        da1, dW2, db2 = _conv1d_circ_bwd(dz2, c["cols2"], self.params["W2"], 16)
        dz1 = da1 * (c["z1"] > 0.0)
        _, dW1, db1 = _conv1d_circ_bwd(dz1, c["cols1"], self.params["W1"], 16)

        grads = {
            "W1": dW1, "b1": db1, "W2": dW2, "b2": db2,
            "Wh1": dWh1, "bh1": dbh1, "Wh2": dWh2, "bh2": dbh2,
        }
        if weight_decay > 0.0:
            for k in ("W1", "W2", "Wh1", "Wh2"):
                loss += 0.5 * weight_decay * float(np.sum(self.params[k] ** 2))
                grads[k] = grads[k] + weight_decay * self.params[k]

        stats = {
            "dead_r1": float(np.mean(c["z1"] <= 0.0)),
            "dead_r2": float(np.mean(c["z2"] <= 0.0)),
            "dead_rh": float(np.mean(c["zh"] <= 0.0)),
        }
        return loss, grads, stats

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_cache(X_raw * self.input_scale)
        return _sigmoid(logits) if self.task == "binary" else _softmax(logits)

    def quantize_int8(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Symmetric per-output-channel `int8` weight quantization (`SIMULATED_INT8_EVAL`)."""
        q: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for wk, bk in [("W1", "b1"), ("W2", "b2"), ("Wh1", "bh1"), ("Wh2", "bh2")]:
            Wq, sW = _quant_sym_int8_last(self.params[wk])
            q[wk] = (Wq, sW, self.params[bk].astype(np.float32))
        return q

    def predict_proba_int8_sim(self, X_raw: np.ndarray, qparams: dict) -> np.ndarray:
        """Simulated symmetric `int8` weight x dynamic `int8` activation (`int32` acc)."""
        Xs = (X_raw * self.input_scale).astype(np.float32)
        B = Xs.shape[0]
        logits_all = np.empty((B,) if self.task == "binary" else (B, 8), dtype=np.float32)

        def _conv_q(x_f: np.ndarray, qentry) -> np.ndarray:
            Wq, sW, b = qentry
            k, cin, cout = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * cin, cout).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def _lin_q(x_f: np.ndarray, qentry, relu: bool) -> np.ndarray:
            Wq, sW, b = qentry
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        for n in range(B):
            a1 = _conv_q(Xs[n], qparams["W1"])
            a2 = _conv_q(a1, qparams["W2"])
            if self.task == "binary":
                feat = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
                ah = _lin_q(feat, qparams["Wh1"], relu=True)
                logits_all[n] = _lin_q(ah, qparams["Wh2"], relu=False)[0, 0]
            else:
                feat = np.concatenate([a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1)
                ah = _lin_q(feat, qparams["Wh1"], relu=True)
                logits_all[n] = _lin_q(ah, qparams["Wh2"], relu=False)[:, 0]

        return _sigmoid(logits_all.astype(np.float64)) if self.task == "binary" else _softmax(logits_all.astype(np.float64))

    def fit(
        self,
        X_tr_raw: np.ndarray,
        y_tr: np.ndarray,
        X_va_raw: np.ndarray,
        y_va: np.ndarray,
        epochs: int = 80,
        batch_size: int = 64,
        lr: float = 4e-3,
        weight_decay: float = 1e-4,
        seed: int = 42,
        aug_flip_fn=None,
        aug_shift_prob: float = 0.5,
        aug_flip_prob: float = 0.5,
        shift_sign: int = -1,
    ) -> List[Dict[str, float]]:
        """Train with Adam + cosine LR + best-val checkpointing.

        `shift_sign=-1` matches CW-indexed `pyeit` rings (`-22.5 deg/step`); use `+1` for CCW `CEMMesh`.
        """
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(seed)
        self.input_scale = float(1.0 / max(np.std(X_tr_raw), 1e-8))
        Xtr = (X_tr_raw * self.input_scale).astype(np.float64)
        Xva = (X_va_raw * self.input_scale).astype(np.float64)

        pos_w = 1.0
        if self.task == "binary":
            pos_w = float(max(int(np.sum(y_tr == 0)), 1) / max(int(np.sum(y_tr == 1)), 1))

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_score = -1.0
        best_params = {k: val.copy() for k, val in self.params.items()}
        history: List[Dict[str, float]] = []
        N = Xtr.shape[0]

        for ep in range(1, epochs + 1):
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            ep_loss = 0.0
            dead_sum = 0.0
            n_b = 0
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                Xb = Xtr[bi].copy()
                yb = y_tr[bi].copy()
                if aug_flip_fn is not None and aug_flip_prob > 0:
                    Xb, yb = aug_flip_fn(Xb, yb, rng, aug_flip_prob)
                if aug_shift_prob > 0:
                    for i in range(Xb.shape[0]):
                        if rng.random() < aug_shift_prob:
                            if self.task == "binary":
                                Xb[i] = np.roll(Xb[i], shift=int(rng.integers(0, 16)), axis=0)
                            else:
                                s_sh = int(rng.integers(0, 8))
                                Xb[i] = np.roll(Xb[i], shift=shift_sign * 2 * s_sh, axis=0)
                                yb[i] = (int(yb[i]) + s_sh) % 8

                loss, grads, stats = self.loss_and_grads(Xb, yb, weight_decay=weight_decay, pos_weight=pos_w)
                ep_loss += loss
                dead_sum += (stats["dead_r1"] + stats["dead_r2"] + stats["dead_rh"]) / 3.0
                n_b += 1
                step += 1
                bc1 = 1.0 - b1**step
                bc2 = 1.0 - b2**step
                for k in self.params:
                    m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                    self.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

            val_logits, _ = self.forward_cache(Xva)
            if self.task == "binary":
                p_va = _sigmoid(val_logits)
                val_metric = float(roc_auc_score(y_va, p_va))
                val_loss = float(np.mean(np.logaddexp(0.0, val_logits) - y_va.astype(np.float64) * val_logits))
            else:
                p_va = _softmax(val_logits)
                val_metric = float(np.mean(np.argmax(p_va, axis=1) == y_va))
                val_loss = float(-np.mean(np.log(np.clip(p_va[np.arange(len(y_va)), y_va.astype(int)], 1e-12, 1.0))))
            if val_metric >= best_score:
                best_score = val_metric
                best_params = {k: val.copy() for k, val in self.params.items()}
            history.append({
                "epoch": ep,
                "train_loss": ep_loss / max(n_b, 1),
                "val_loss": val_loss,
                "val_metric": val_metric,
                "dead_relu_frac": dead_sum / max(n_b, 1),
            })

        self.params = best_params
        return history


def verify_circcnn_gradients(eps: float = 1e-6) -> float:
    """Central finite-difference gradient check for both `binary` and `sector8` heads."""
    rng = np.random.default_rng(123)
    max_rel = 0.0
    for task in ("binary", "sector8"):
        net = TinyCircular1DCNN(C_in=12, task=task, H1=4, H2=4, Hh=4, k=3, seed=7)
        for bk in ("b1", "b2", "bh1", "bh2"):
            net.params[bk] = rng.normal(0.0, 0.25, size=net.params[bk].shape)
        X = rng.normal(0.0, 1.0, size=(3, 16, 12))
        y = np.array([0, 1, 1]) if task == "binary" else np.array([0, 3, 7])
        pos_w = 1.3 if task == "binary" else 1.0
        _, grads, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pos_w)
        for k in net.params:
            it = np.nditer(net.params[k], flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(net.params[k][idx])
                net.params[k][idx] = orig + eps
                lp, _, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pos_w)
                net.params[k][idx] = orig - eps
                lm, _, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=pos_w)
                net.params[k][idx] = orig
                num = (lp - lm) / (2.0 * eps)
                ana = float(grads[k][idx])
                rel = abs(ana - num) / max(abs(ana), abs(num), 1e-4)
                max_rel = max(max_rel, rel)
                it.iternext()
    return max_rel
