"""Shared-trunk circular 1D CNN and multi-shape specificity-calibration helpers.

Promoted from verified read-only explorations:
  - Opsi C (`68bb7e0`): `stage3d_opsiC_pperp_spec_cal_circcnn` (`2D_4LAYER_CEM_HZ_1M`)
  - Multi-Anatomy 3D FVM Check (`cb3ac82`): `stage3d_multi_anatomy_3d_fvm_check`
    (`3D_PARAMETRIC_4LAYER_FVM_CEM`, `5.0 mm`, `44` parametric heads; `3888381` `.msh`
    `NOT_PRESENT_LOCALLY`)

Key verified provenance & design notes:
  - **Protocol recommendation (`G2a` staggered 2-ring):** `OPP8_PRIMARY_SKIP5_CONFIRM` /
    `DUAL_MODE` retained. Under matched `Ens_M_r32` `P_perp`, `opp_unique_d8` (`96 ch`,
    `2x` fps) matches/beats `skip5_d6` (`192 ch`) on `Sec8` and `PE/R`, while `skip5_d6`
    delivers `~+22 pp` higher `71 dB` recall under `shape_max95_Mval` (`0.809-0.984` vs
    `opp8` `0.587-0.768`, threshold jump `1.090x` vs `2.557x`).
  - **`Ens_M_r32` equalization rationale:** In `cb3ac82`, single-anatomy `H0_r32` matched
    `test_ID` geometry exactly and suppressed `test_ID` nulls by `13.626x` (`opp8`) /
    `13.825x` (`skip5`) vs `2.858x` / `2.865x` on `M_val`. At `78 dB`, `val_th_95` then
    collapsed `test_ID` `actual_Spec` to `0.18750` (`opp8`) / `0.08500` (`skip5`), with
    `AUROC` dipping to `0.98221` / `0.96708` (`INCONCLUSIVE_NO_SAVED_LOGITS` for deeper
    per-logit isolation). Multi-anatomy `Ens_M_r32` equalized null suppression
    (`4.547x/4.565x` `test_ID` vs `4.293x/4.321x` `M_val`) and restored `test_ID`
    `actual_Spec` to `0.94875` / `0.93375` (`AUROC=0.99985/0.99998`).
  - **Scope labels:**
      * Parameter/RAM counters are `ESTIMATED_INT8_BYTES` (analytical Flash/weight layout
        only; **excludes** SRAM activation buffers and MCU runtime overhead).
      * Quantized inference is `SIMULATED_INT8_EVAL` (`int32` accumulators in NumPy;
        NOT physical MCU latency or deployed firmware output).
  - **Dependencies:** Pure NumPy + Python standard library only (no `torch` / `sklearn`).
"""

from __future__ import annotations

import numbers
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    _quant_sym_int8_last,
    _quant_sym_int8_tensor,
)

__all__ = [
    "ESTIMATED_INT8_BYTES_TAG",
    "SIMULATED_INT8_EVAL_TAG",
    "expand_opp8_to_ring16",
    "make_ring_tensor",
    "SharedEquivCircCNN",
    "conformal_quantile",
    "fit_null_thresholds",
    "fit_w3a_wn_q95_max_threshold",
    "evaluate_threshold_diagnostics",
    "audit_zero_and_white_noise_fpr",
]

_SUPPORTED_RING_PROTOCOLS = ("opp_unique_d8", "skip5_d6")
_SUMMARY_QUANTILES = (0.05, 0.50, 0.95)


# ---------------------------------------------------------------------------
# Validation & Pure-NumPy Utility Helpers
# ---------------------------------------------------------------------------


def _validate_real_array(
    arr_like: Any,
    name: str,
    *,
    ndim: Optional[int] = None,
    min_ndim: Optional[int] = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Convert input to a real floating ndarray and reject bool, complex, NaN, and Inf."""
    arr = np.asarray(arr_like)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real numeric (not bool/complex), got dtype {arr.dtype}")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got shape {arr.shape}")
    if min_ndim is not None and arr.ndim < min_ndim:
        raise ValueError(f"{name} must have at least {min_ndim} dims, got shape {arr.shape}")
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    out = arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN/Inf)")
    return out


def _validate_pos_int(val: Any, name: str, *, odd: bool = False) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    ival = int(val)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}")
    if odd and (ival % 2 == 0):
        raise ValueError(f"{name} must be odd for symmetric circular padding, got {ival}")
    return ival


def _validate_alpha(alpha: Any) -> float:
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, numbers.Real):
        raise ValueError(f"alpha must be a real float in (0, 1), got {alpha!r}")
    a = float(alpha)
    if not np.isfinite(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must be finite and strictly in (0, 1), got {alpha!r}")
    return a


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _circ_conv_fwd(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = W.shape[0]
    pad = k // 2
    Xp = np.concatenate([X[:, -pad:, :], X, X[:, :pad, :]], axis=1) if pad > 0 else X
    L = X.shape[1]
    cols = np.concatenate([Xp[:, i : i + L, :] for i in range(k)], axis=2)
    return cols @ W.reshape(k * W.shape[1], W.shape[2]) + b, cols


def _circ_conv_bwd(
    dOut: np.ndarray,
    cols: np.ndarray,
    W: np.ndarray,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k, c_in, c_out = W.shape
    pad = k // 2
    B = dOut.shape[0]
    dOut2 = dOut.reshape(B * L, c_out)
    cols2 = cols.reshape(B * L, k * c_in)
    dW = (cols2.T @ dOut2).reshape(k, c_in, c_out)
    db = dOut2.sum(axis=0)
    dcols = (dOut2 @ W.reshape(k * c_in, c_out).T).reshape(B, L, k, c_in)
    dXp = np.zeros((B, L + 2 * pad, c_in), dtype=dOut.dtype)
    for i in range(k):
        dXp[:, i : i + L, :] += dcols[:, :, i, :]
    dX = dXp[:, pad : pad + L, :].copy()
    if pad > 0:
        dX[:, -pad:, :] += dXp[:, :pad, :]
        dX[:, :pad, :] += dXp[:, pad + L :, :]
    return dX, dW, db


def _roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Pure-NumPy binary AUROC via Mann-Whitney U with exact average-rank tie handling."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    rank_sum_pos = float(np.sum(ranks[pos]))
    return float((rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _balanced_accuracy_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_pred, dtype=np.int64)
    m1 = y == 1
    m0 = y == 0
    if not np.any(m1) or not np.any(m0):
        return 0.5
    return 0.5 * (float(np.mean(p[m1] == 1)) + float(np.mean(p[m0] == 0)))


def _score_summary(scores: np.ndarray) -> Dict[str, float]:
    p05, med, p95 = np.quantile(scores, _SUMMARY_QUANTILES)
    return {
        "min": float(np.min(scores)),
        "p05": float(p05),
        "med": float(med),
        "p95": float(p95),
        "max": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
    }


def _validate_shape_ids(shape_ids: Any, expected_len: int, name: str) -> np.ndarray:
    arr = np.asarray(shape_ids)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if len(arr) != expected_len:
        raise ValueError(f"{name} length ({len(arr)}) must match scores length ({expected_len})")
    if arr.dtype == np.object_ and any(x is None for x in arr):
        raise ValueError(f"{name} must not contain None entries")
    return arr


# ---------------------------------------------------------------------------
# Ring-Tensor Construction & Antiparallel Expansion
# ---------------------------------------------------------------------------


def expand_opp8_to_ring16(x_opp8: np.ndarray) -> np.ndarray:
    """Exact antiparallel expansion `(..., 8, 12)` -> `(..., 16, 12)` for `opp_unique_d8`.

    Expected input layout:
      - Excitation-relative order (`rel_order=True` from `src.protocols.build_protocol_pairs`),
        where axis `-2` indexes the `8` unique opposite excitations (`dist_exc=8`) and axis `-1`
        indexes the `12` non-current-carrying differential channels per excitation.
      - The second half of excitations (`8..15`) is reconstructed via exact antiparallel symmetry
        `-roll(x_opp8, shift=6, axis=-1)`.

    Cyclic equivariance:
      - Satisfies `roll(ring16, shift=8, axis=-2) == -roll(ring16, shift=6, axis=-1)` with
        exact error `0.0`.
    """
    arr = _validate_real_array(x_opp8, "x_opp8", min_ndim=2)
    if arr.shape[-2:] != (8, 12):
        raise ValueError(
            f"x_opp8 must have trailing shape (8, 12) for opp_unique_d8 rel-order, got {arr.shape}"
        )
    antipar = -np.roll(arr, shift=6, axis=-1)
    return np.concatenate([arr, antipar], axis=-2)


def make_ring_tensor(
    X: np.ndarray,
    protocol: str,
    *,
    normalize_l2: bool = False,
) -> np.ndarray:
    """Convert real-stacked `[Re(M); Im(M)]` `(N, 2M)` rel-order features to `(N, 16, 24)`.

    IMPORTANT:
      - Performs **NO implicit unit-L2 normalization** by default (`normalize_l2=False`),
        preserving signal amplitude for binary anomaly detection and multi-shape threshold
        calibration (`val_th_95`, `conformal_95`, `shape_max95_Mval`).
      - Pass `normalize_l2=True` only when explicitly requesting per-sample unit-L2 scaling
        (zero-norm rows remain zero).

    Supported protocols (in excitation-relative `rel_order=True` order):
      - `"opp_unique_d8"`: `2M = 192` (`M = 96 = 8 x 12`), expanded to `(N, 16, 24)` via
        `expand_opp8_to_ring16`.
      - `"skip5_d6"`: `2M = 384` (`M = 192 = 16 x 12`), reshaped directly to `(N, 16, 24)`.
    """
    if not isinstance(normalize_l2, (bool, np.bool_)):
        raise ValueError(f"normalize_l2 must be a bool, got {normalize_l2!r}")
    if protocol not in _SUPPORTED_RING_PROTOCOLS:
        raise ValueError(
            f"Unsupported protocol={protocol!r}; expected one of {_SUPPORTED_RING_PROTOCOLS}"
        )
    arr = _validate_real_array(X, "X", ndim=2)
    N, D = arr.shape
    expected_d = 192 if protocol == "opp_unique_d8" else 384
    if D != expected_d:
        raise ValueError(
            f"X must have shape (N, {expected_d}) for protocol={protocol!r}, got {arr.shape}"
        )

    work = arr
    if normalize_l2:
        norms = np.linalg.norm(work, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        work = work / safe_norms

    M = D // 2
    re = work[:, :M]
    im = work[:, M:]
    if protocol == "skip5_d6":
        return np.concatenate([re.reshape(N, 16, 12), im.reshape(N, 16, 12)], axis=2)

    re16 = expand_opp8_to_ring16(re.reshape(N, 8, 12))
    im16 = expand_opp8_to_ring16(im.reshape(N, 8, 12))
    return np.concatenate([re16, im16], axis=2)


# ---------------------------------------------------------------------------
# Shared-Trunk Circular 1D CNN (Exact Shift Equivariance, Pure NumPy)
# ---------------------------------------------------------------------------


class SharedEquivCircCNN:
    """Pure-NumPy shared-trunk circular 1D CNN with exact shift equivariance.

    Architecture (`L=16` ring, default `C_in=24`, `hidden_ch=8` or `12`):
      Trunk (shared across all heads):
        - `CircConv1d(C_in -> H1, k) + ReLU`
        - `CircConv1d(H1   -> H2, k) + ReLU` -> `a2 (B, 16, H2)`
      Heads:
        - `binary`: `[mean(a2), max(a2)] (2*H2) -> Linear(Hh)+ReLU -> Linear(1)`
        - `2class`: `[mean(a2), max(a2)] (2*H2) -> Linear(Hh)+ReLU -> Linear(1)`
        - `sector8`: pair `[a2[:, 2s], a2[:, 2s+1]] (2*H2) x 8 -> Linear(Hh)+ReLU -> Linear(1)`
        - `xy` (optional): per-el `a2[:, l] (H2) x 16 -> Linear(Hh)+ReLU -> Linear(2)`
          using `softmax(attn) * sigmoid(rad) @ unit_vecs`.

    Exact equivariance (when ring input is in `rel_order=True`):
      - `binary` & `2class`: 1-electrode (`22.5 deg`) shift invariant.
      - `sector8`: 2-electrode (`45 deg CCW`) shift equivariant (rolls sector logits by `+1`).
      - `xy`: 1-electrode (`22.5 deg CCW`) shift equivariant (rotates output by `R(+22.5 deg)`).

    Scope tags:
      - Footprint reports `ESTIMATED_INT8_BYTES` (analytical weights + int32 biases + float32
        scales + header; **excludes** SRAM activation buffers and MCU runtime overhead).
      - Quantized inference uses `SIMULATED_INT8_EVAL` (`int32` accumulator in NumPy).
    """

    def __init__(
        self,
        C_in: int = 24,
        hidden_ch: int = 8,
        Hh: int = 8,
        k: int = 3,
        include_xy: bool = True,
        seed: int = 42,
        *,
        H1: Optional[int] = None,
        H2: Optional[int] = None,
        extra_2cls_dim: int = 0,
    ) -> None:
        if not isinstance(include_xy, (bool, np.bool_)):
            raise ValueError(f"include_xy must be a bool, got {include_xy!r}")
        if isinstance(extra_2cls_dim, (bool, np.bool_)) or not isinstance(
            extra_2cls_dim, numbers.Integral
        ) or int(extra_2cls_dim) < 0:
            raise ValueError(f"extra_2cls_dim must be an int >= 0, got {extra_2cls_dim!r}")
        self.C_in = _validate_pos_int(C_in, "C_in")
        self.hidden_ch = _validate_pos_int(hidden_ch, "hidden_ch")
        self.H1 = self.hidden_ch if H1 is None else _validate_pos_int(H1, "H1")
        self.H2 = self.hidden_ch if H2 is None else _validate_pos_int(H2, "H2")
        self.Hh = _validate_pos_int(Hh, "Hh")
        self.k = _validate_pos_int(k, "k", odd=True)
        self.include_xy = bool(include_xy)
        self.extra_2cls_dim = int(extra_2cls_dim)
        self.input_scale: float = 1.0
        self.sector_pairs = np.arange(16, dtype=np.int32).reshape(8, 2)
        angles = np.arange(16, dtype=np.float64) * (2.0 * np.pi / 16.0)
        self.unit_vecs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        rng = np.random.default_rng(seed)
        h1, h2, hh, kk, cin = self.H1, self.H2, self.Hh, self.k, self.C_in
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (kk * cin)), size=(kk, cin, h1)),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (kk * h1)), size=(kk, h1, h2)),
            "b2": np.zeros(h2, dtype=np.float64),
            # Binary head
            "Wb1": rng.normal(0.0, np.sqrt(2.0 / (2 * h2)), size=(2 * h2, hh)),
            "bb1": np.zeros(hh, dtype=np.float64),
            "Wb2": rng.normal(0.0, np.sqrt(1.0 / hh), size=(hh, 1)),
            "bb2": np.zeros(1, dtype=np.float64),
            # 2-class head
            "Wc1": rng.normal(0.0, np.sqrt(2.0 / (2 * h2)), size=(2 * h2, hh)),
            "bc1": np.zeros(hh, dtype=np.float64),
            "Wc2": rng.normal(0.0, np.sqrt(1.0 / hh), size=(hh, 1)),
            "bc2": np.zeros(1, dtype=np.float64),
            # Sector8 head
            "Ws1": rng.normal(0.0, np.sqrt(2.0 / (2 * h2)), size=(2 * h2, hh)),
            "bs1": np.zeros(hh, dtype=np.float64),
            "Ws2": rng.normal(0.0, np.sqrt(1.0 / hh), size=(hh, 1)),
            "bs2": np.zeros(1, dtype=np.float64),
        }
        if self.include_xy:
            self.params.update(
                {
                    "Wx1": rng.normal(0.0, np.sqrt(2.0 / h2), size=(h2, hh)),
                    "bx1": np.zeros(hh, dtype=np.float64),
                    "Wx2": rng.normal(0.0, np.sqrt(1.0 / hh), size=(hh, 2)),
                    "bx2": np.zeros(2, dtype=np.float64),
                }
            )
        if self.extra_2cls_dim > 0:
            # Isolated RNG preserves bit-identical trunk/bin/s8/xy initial weights vs default
            rng_ex = np.random.default_rng(seed + 999)
            in_c = 2 * h2 + self.extra_2cls_dim
            self.params["Wc1"] = rng_ex.normal(0.0, np.sqrt(2.0 / in_c), size=(in_c, hh))

    def _quant_pairs(self) -> List[Tuple[str, str]]:
        pairs = [
            ("W1", "b1"),
            ("W2", "b2"),
            ("Wb1", "bb1"),
            ("Wb2", "bb2"),
            ("Wc1", "bc1"),
            ("Wc2", "bc2"),
            ("Ws1", "bs1"),
            ("Ws2", "bs2"),
        ]
        if self.include_xy:
            pairs.extend([("Wx1", "bx1"), ("Wx2", "bx2")])
        return pairs

    def _validate_ring_input(self, X: Any, name: str = "X") -> np.ndarray:
        arr = _validate_real_array(X, name, ndim=3)
        if arr.shape[1] != 16 or arr.shape[2] != self.C_in:
            raise ValueError(f"{name} must have shape (B, 16, {self.C_in}), got {arr.shape}")
        return arr

    def _validate_extra_2cls(self, X_extra: Any, batch_size: int) -> Optional[np.ndarray]:
        if self.extra_2cls_dim == 0:
            if X_extra is not None:
                raise ValueError("X_extra must be None when extra_2cls_dim == 0")
            return None
        if X_extra is None:
            raise ValueError(
                f"X_extra with shape ({batch_size}, {self.extra_2cls_dim}) is required "
                f"when extra_2cls_dim == {self.extra_2cls_dim}"
            )
        arr = _validate_real_array(X_extra, "X_extra", ndim=2)
        if arr.shape != (batch_size, self.extra_2cls_dim):
            raise ValueError(
                f"X_extra must have shape ({batch_size}, {self.extra_2cls_dim}), got {arr.shape}"
            )
        return arr.astype(np.float64, copy=False)

    def get_params(self) -> Dict[str, np.ndarray]:
        """Return a deep copy of all trainable parameter arrays."""
        return {k: v.copy() for k, v in self.params.items()}

    def set_params(
        self,
        params: Dict[str, np.ndarray],
        *,
        input_scale: Optional[float] = None,
    ) -> None:
        """Validate and load a parameter dictionary (and optional positive `input_scale`)."""
        expected_keys = set(self.params.keys())
        actual_keys = set(params.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(f"params key mismatch: missing={missing}, extra={extra}")

        validated: Dict[str, np.ndarray] = {}
        for k, cur in self.params.items():
            arr = _validate_real_array(params[k], f"params[{k!r}]", ndim=cur.ndim)
            if arr.shape != cur.shape:
                raise ValueError(
                    f"params[{k!r}] must have shape {cur.shape}, got {arr.shape}"
                )
            validated[k] = arr.astype(np.float64, copy=True)

        if input_scale is not None:
            if isinstance(input_scale, (bool, np.bool_)) or not isinstance(
                input_scale, numbers.Real
            ):
                raise ValueError(f"input_scale must be a positive real number, got {input_scale!r}")
            sc = float(input_scale)
            if not np.isfinite(sc) or sc <= 0.0:
                raise ValueError(f"input_scale must be finite and > 0, got {input_scale!r}")
            self.input_scale = sc

        self.params = validated

    def estimate_int8_bytes_and_macs(self) -> Dict[str, Any]:
        """Analytical parameter count, `ESTIMATED_INT8_BYTES`, and worst-case MACs/frame.

        Layout formula matches Opsi C (`68bb7e0`) and Multi-Anatomy 3D (`cb3ac82`):
          `est_int8_bytes = n_weights * 1 + n_biases * 8 + 4`
          (1 B/int8 weight + 4 B/int32 bias + 4 B/float32 per-channel scale + 4 B header;
          **excludes** SRAM activation buffers and MCU runtime overhead).
        """
        L = 16
        w_trunk = self.params["W1"].size + self.params["W2"].size
        b_trunk = self.params["b1"].size + self.params["b2"].size
        mac_trunk = L * w_trunk

        def _h(prefix: str, mult: int) -> Tuple[int, int, int]:
            nw = self.params[f"{prefix}1"].size + self.params[f"{prefix}2"].size
            nb = self.params[f"b{prefix[1]}1"].size + self.params[f"b{prefix[1]}2"].size
            return nw, nb, mult * nw

        nw_b, nb_b, mac_b = _h("Wb", 1)
        nw_c, nb_c, mac_c = _h("Wc", 1)
        nw_s, nb_s, mac_s = _h("Ws", 8)
        nw_x, nb_x, mac_x = _h("Wx", 16) if self.include_xy else (0, 0, 0)

        nw_3 = w_trunk + nw_b + nw_c + nw_s
        nb_3 = b_trunk + nb_b + nb_c + nb_s
        nw_4 = nw_3 + nw_x
        nb_4 = nb_3 + nb_x

        return {
            "n_params_3head": int(nw_3 + nb_3),
            "n_params_4head": int(nw_4 + nb_4),
            "trunk_macs": int(mac_trunk),
            "bin_macs": int(mac_b),
            "cls2_macs": int(mac_c),
            "s8_macs": int(mac_s),
            "xy_macs": int(mac_x),
            "macs_3head_worst": int(mac_trunk + mac_b + mac_c + mac_s),
            "macs_4head_worst": int(mac_trunk + mac_b + mac_c + mac_s + mac_x),
            "est_int8_bytes_3head": int(nw_3 + 8 * nb_3 + 4),
            "est_int8_bytes_4head": int(nw_4 + 8 * nb_4 + 4),
            "flash_fp32_bytes_4head": int((nw_4 + nb_4) * 4 + 4),
            "byte_scope": ESTIMATED_INT8_BYTES_TAG,
            "sim_eval_scope": SIMULATED_INT8_EVAL_TAG,
            "excludes_sram_activations": True,
        }

    def footprint(self) -> Dict[str, Any]:
        """Alias for `estimate_int8_bytes_and_macs()`."""
        return self.estimate_int8_bytes_and_macs()

    def forward_cache(
        self,
        X: np.ndarray,
        X_extra: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Run FP64 forward pass returning raw logits (`bin`, `2cls`, `s8`, optional `xy`) and cache."""
        Xf = self._validate_ring_input(X, "X").astype(np.float64, copy=False)
        B = Xf.shape[0]
        Xe = self._validate_extra_2cls(X_extra, B)
        z1, cols1 = _circ_conv_fwd(Xf, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _circ_conv_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)

        p_mean = a2.mean(axis=1)
        idx_max = np.argmax(a2, axis=1)
        p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
        feat_pool = np.concatenate([p_mean, p_max], axis=1)

        # Binary head (never consumes X_extra, preserving bin zero/WN FPR safety)
        zh_b = feat_pool @ self.params["Wb1"] + self.params["bb1"]
        ah_b = np.maximum(zh_b, 0.0)
        out_b = (ah_b @ self.params["Wb2"] + self.params["bb2"])[:, 0]

        # 2-class head (optional side-channel concatenation)
        feat_c = np.concatenate([feat_pool, Xe], axis=1) if Xe is not None else feat_pool
        zh_c = feat_c @ self.params["Wc1"] + self.params["bc1"]
        ah_c = np.maximum(zh_c, 0.0)
        out_c = (ah_c @ self.params["Wc2"] + self.params["bc2"])[:, 0]

        # Sector8 head
        p0 = a2[:, self.sector_pairs[:, 0], :]
        p1 = a2[:, self.sector_pairs[:, 1], :]
        feat_s = np.concatenate([p0, p1], axis=2).reshape(B * 8, 2 * self.H2)
        zh_s = feat_s @ self.params["Ws1"] + self.params["bs1"]
        ah_s = np.maximum(zh_s, 0.0)
        out_s = (ah_s @ self.params["Ws2"] + self.params["bs2"]).reshape(B, 8)

        outs: Dict[str, np.ndarray] = {"bin": out_b, "2cls": out_c, "s8": out_s}
        cache: Dict[str, np.ndarray] = {
            "X": Xf,
            "cols1": cols1,
            "z1": z1,
            "cols2": cols2,
            "z2": z2,
            "a2": a2,
            "idx_max": idx_max,
            "feat_pool": feat_pool,
            "feat_c": feat_c,
            "zh_b": zh_b,
            "ah_b": ah_b,
            "zh_c": zh_c,
            "ah_c": ah_c,
            "feat_s": feat_s,
            "zh_s": zh_s,
            "ah_s": ah_s,
        }
        if self.include_xy:
            feat_x = a2.reshape(B * 16, self.H2)
            zh_x = feat_x @ self.params["Wx1"] + self.params["bx1"]
            ah_x = np.maximum(zh_x, 0.0)
            raw_x = (ah_x @ self.params["Wx2"] + self.params["bx2"]).reshape(B, 16, 2)
            att = _softmax(raw_x[:, :, 0], axis=1)
            rad = _sigmoid(raw_x[:, :, 1])
            outs["xy"] = (att * rad) @ self.unit_vecs
            cache.update({"feat_x": feat_x, "zh_x": zh_x, "ah_x": ah_x, "att": att, "rad": rad})
        return outs, cache

    def loss_and_grads(
        self,
        X: np.ndarray,
        y_bin: np.ndarray,
        y_2cls: np.ndarray,
        y_s8: np.ndarray,
        y_xy: Optional[np.ndarray] = None,
        *,
        X_extra: Optional[np.ndarray] = None,
        w_bin: float = 1.0,
        w_2cls: float = 0.6,
        w_s8: float = 0.7,
        w_xy: float = 0.8,
        pos_weight_bin: float = 1.0,
        pos_weight_2cls: float = 1.0,
        weight_decay: float = 5e-4,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        """Compute multi-task loss and exact analytic gradients across all active heads."""
        outs, c = self.forward_cache(X, X_extra=X_extra)
        B = c["X"].shape[0]
        yb_raw = _validate_real_array(y_bin, "y_bin", ndim=1)
        yc_raw = _validate_real_array(y_2cls, "y_2cls", ndim=1)
        ys_raw = _validate_real_array(y_s8, "y_s8", ndim=1)
        if not (len(yb_raw) == len(yc_raw) == len(ys_raw) == B):
            raise ValueError(
                f"Label lengths must all match batch size B={B}; got "
                f"{len(yb_raw)}, {len(yc_raw)}, {len(ys_raw)}"
            )
        yxy_arr: Optional[np.ndarray] = None
        if y_xy is not None:
            yxy_arr = _validate_real_array(y_xy, "y_xy", ndim=2)
            if yxy_arr.shape != (B, 2):
                raise ValueError(f"y_xy must have shape ({B}, 2), got {yxy_arr.shape}")

        yb = yb_raw.astype(np.float64)
        ma = yb > 0.5
        n_a = int(np.sum(ma))

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        da2 = np.zeros((B, 16, self.H2), dtype=np.float64)
        losses = {"bin": 0.0, "2cls": 0.0, "s8": 0.0, "xy": 0.0}

        # 1. Binary head (all samples)
        pb = _sigmoid(outs["bin"])
        wb = np.where(ma, pos_weight_bin, 1.0)
        lb = float(np.mean(wb * (np.logaddexp(0.0, outs["bin"]) - yb * outs["bin"])))
        losses["bin"] = lb
        dlog_b = (w_bin * wb * (pb - yb) / B)[:, None]
        dah_b = dlog_b @ self.params["Wb2"].T
        grads["Wb2"] = c["ah_b"].T @ dlog_b
        grads["bb2"] = dlog_b.sum(axis=0)
        dzh_b = dah_b * (c["zh_b"] > 0.0)
        grads["Wb1"] = c["feat_pool"].T @ dzh_b
        grads["bb1"] = dzh_b.sum(axis=0)
        dfeat_p = dzh_b @ self.params["Wb1"].T

        # 2. 2-class head (anomalies only)
        if n_a > 0 and w_2cls > 0.0:
            yc = yc_raw.astype(np.float64)
            mc = ma & (yc >= 0.0)
            n_c = int(np.sum(mc))
            if n_c > 0:
                logits_c = outs["2cls"][mc]
                yt_c = yc[mc]
                pc = _sigmoid(logits_c)
                wc = np.where(yt_c > 0.5, pos_weight_2cls, 1.0)
                lc = float(np.mean(wc * (np.logaddexp(0.0, logits_c) - yt_c * logits_c)))
                losses["2cls"] = lc
                dlog_c_full = np.zeros((B, 1), dtype=np.float64)
                dlog_c_full[mc, 0] = w_2cls * wc * (pc - yt_c) / n_c
                dah_c = dlog_c_full @ self.params["Wc2"].T
                grads["Wc2"] = c["ah_c"].T @ dlog_c_full
                grads["bc2"] = dlog_c_full.sum(axis=0)
                dzh_c = dah_c * (c["zh_c"] > 0.0)
                grads["Wc1"] = c["feat_c"].T @ dzh_c
                grads["bc1"] = dzh_c.sum(axis=0)
                dfeat_c = dzh_c @ self.params["Wc1"].T
                dfeat_p = dfeat_p + dfeat_c[:, : 2 * self.H2]

        # Backprop pooled mean/max feature into a2
        da2 += (dfeat_p[:, : self.H2] / 16.0)[:, None, :]
        np.add.at(
            da2,
            (np.arange(B)[:, None], c["idx_max"], np.arange(self.H2)[None, :]),
            dfeat_p[:, self.H2 :],
        )

        # 3. Sector8 head (anomalies only)
        if n_a > 0 and w_s8 > 0.0:
            probs_s = _softmax(outs["s8"][ma], axis=1)
            yi_s = ys_raw[ma].astype(np.int64)
            if np.any((yi_s < 0) | (yi_s >= 8)):
                raise ValueError("y_s8 anomaly labels must be in [0, 7]")
            ls = float(-np.mean(np.log(np.clip(probs_s[np.arange(n_a), yi_s], 1e-12, 1.0))))
            losses["s8"] = ls
            dlog_s_a = probs_s.copy()
            dlog_s_a[np.arange(n_a), yi_s] -= 1.0
            dlog_s_a = w_s8 * dlog_s_a / n_a
            dlog_s_full = np.zeros((B, 8), dtype=np.float64)
            dlog_s_full[ma] = dlog_s_a
            dlog_s_2 = dlog_s_full.reshape(B * 8, 1)
            dah_s = dlog_s_2 @ self.params["Ws2"].T
            grads["Ws2"] = c["ah_s"].T @ dlog_s_2
            grads["bs2"] = dlog_s_2.sum(axis=0)
            dzh_s = dah_s * (c["zh_s"] > 0.0)
            grads["Ws1"] = c["feat_s"].T @ dzh_s
            grads["bs1"] = dzh_s.sum(axis=0)
            dfeat_s = (dzh_s @ self.params["Ws1"].T).reshape(B, 8, 2 * self.H2)
            np.add.at(
                da2, (slice(None), self.sector_pairs[:, 0], slice(None)), dfeat_s[:, :, : self.H2]
            )
            np.add.at(
                da2, (slice(None), self.sector_pairs[:, 1], slice(None)), dfeat_s[:, :, self.H2 :]
            )

        # 4. Equivariant xy head (anomalies only)
        if self.include_xy and yxy_arr is not None and n_a > 0 and w_xy > 0.0:
            diff_a = outs["xy"][ma] - yxy_arr[ma]
            lx = float(0.5 * np.mean(np.sum(diff_a ** 2, axis=1)))
            losses["xy"] = lx
            dout_x = np.zeros((B, 2), dtype=np.float64)
            dout_x[ma] = w_xy * diff_a / n_a
            dwr = dout_x @ self.unit_vecs.T
            att, rad = c["att"], c["rad"]
            datt = dwr * rad
            drad = dwr * att
            dot = np.sum(datt * att, axis=1, keepdims=True)
            draw = np.stack([att * (datt - dot), drad * rad * (1.0 - rad)], axis=2).reshape(
                B * 16, 2
            )
            dah_x = draw @ self.params["Wx2"].T
            grads["Wx2"] = c["ah_x"].T @ draw
            grads["bx2"] = draw.sum(axis=0)
            dzh_x = dah_x * (c["zh_x"] > 0.0)
            grads["Wx1"] = c["feat_x"].T @ dzh_x
            grads["bx1"] = dzh_x.sum(axis=0)
            da2 += (dzh_x @ self.params["Wx1"].T).reshape(B, 16, self.H2)

        # Shared circular Conv1d trunk backward
        dz2 = da2 * (c["z2"] > 0.0)
        da1, dW2, db2 = _circ_conv_bwd(dz2, c["cols2"], self.params["W2"], 16)
        dz1 = da1 * (c["z1"] > 0.0)
        _, dW1, db1 = _circ_conv_bwd(dz1, c["cols1"], self.params["W1"], 16)
        grads["W2"], grads["b2"] = dW2, db2
        grads["W1"], grads["b1"] = dW1, db1

        total = (
            w_bin * losses["bin"]
            + w_2cls * losses["2cls"]
            + w_s8 * losses["s8"]
            + w_xy * losses["xy"]
        )
        if weight_decay > 0.0:
            for k in self.params:
                if k.startswith("W"):
                    total += 0.5 * weight_decay * float(np.sum(self.params[k] ** 2))
                    grads[k] = grads[k] + weight_decay * self.params[k]
        losses["total"] = float(total)
        return float(total), grads, losses

    def predict(
        self,
        X_raw: np.ndarray,
        X_extra: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Run FP64 inference returning probabilities (`bin`, `2cls`, `s8`) and optional `xy`."""
        Xr = self._validate_ring_input(X_raw, "X_raw")
        outs, _ = self.forward_cache(Xr * self.input_scale, X_extra=X_extra)
        res: Dict[str, np.ndarray] = {
            "bin": _sigmoid(outs["bin"]),
            "2cls": _sigmoid(outs["2cls"]),
            "s8": _softmax(outs["s8"], axis=1),
        }
        if self.include_xy:
            res["xy"] = outs["xy"]
        return res

    def quantize_int8_sim(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Symmetric per-output-channel int8 quantization (`SIMULATED_INT8_EVAL`)."""
        q: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for wk, bk in self._quant_pairs():
            Wq, sW = _quant_sym_int8_last(self.params[wk].astype(np.float32))
            q[wk] = (Wq, sW, self.params[bk].astype(np.float32))
        return q

    def forward_int8_sim(
        self,
        X_raw: np.ndarray,
        qparams: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
        *,
        X_extra: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Simulated int8 inference using `int32` accumulators (`SIMULATED_INT8_EVAL`)."""
        Xr = self._validate_ring_input(X_raw, "X_raw")
        Xe = self._validate_extra_2cls(X_extra, Xr.shape[0])
        Xe_f = Xe.astype(np.float32) if Xe is not None else None
        qp = self.quantize_int8_sim() if qparams is None else qparams
        expected_wkeys = {wk for wk, _ in self._quant_pairs()}
        if set(qp.keys()) != expected_wkeys:
            raise ValueError(
                f"qparams keys mismatch: expected {sorted(expected_wkeys)}, "
                f"got {sorted(qp.keys())}"
            )

        Xs = (Xr * self.input_scale).astype(np.float32)
        B = Xs.shape[0]
        ob = np.empty((B,), dtype=np.float32)
        oc = np.empty((B,), dtype=np.float32)
        os8 = np.empty((B, 8), dtype=np.float32)
        oxy = np.empty((B, 2), dtype=np.float32) if self.include_xy else None

        def _conv_q(
            x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray]
        ) -> np.ndarray:
            Wq, sW, b = qe
            k, c_in, c_out = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * c_in, c_out).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def _lin_q(
            x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray], relu: bool
        ) -> np.ndarray:
            Wq, sW, b = qe
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        for n in range(B):
            a1 = _conv_q(Xs[n], qp["W1"])
            a2 = _conv_q(a1, qp["W2"])
            fp = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
            fc = np.concatenate([fp, Xe_f[n : n + 1]], axis=1) if Xe_f is not None else fp
            ob[n] = _lin_q(_lin_q(fp, qp["Wb1"], True), qp["Wb2"], False)[0, 0]
            oc[n] = _lin_q(_lin_q(fc, qp["Wc1"], True), qp["Wc2"], False)[0, 0]
            fs = np.concatenate(
                [a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1
            )
            os8[n] = _lin_q(_lin_q(fs, qp["Ws1"], True), qp["Ws2"], False)[:, 0]
            if self.include_xy and oxy is not None:
                raw = _lin_q(_lin_q(a2, qp["Wx1"], True), qp["Wx2"], False)
                att = _softmax(raw[:, 0].astype(np.float64))[None, :]
                rad = _sigmoid(raw[:, 1].astype(np.float64))[None, :]
                oxy[n] = ((att * rad) @ self.unit_vecs).astype(np.float32)[0]

        res: Dict[str, np.ndarray] = {
            "bin": _sigmoid(ob.astype(np.float64)),
            "2cls": _sigmoid(oc.astype(np.float64)),
            "s8": _softmax(os8.astype(np.float64), axis=1),
        }
        if self.include_xy and oxy is not None:
            res["xy"] = oxy.astype(np.float64)
        return res

    def fit(
        self,
        X_tr_raw: np.ndarray,
        y_bin_tr: np.ndarray,
        y_2cls_tr: np.ndarray,
        y_s8_tr: np.ndarray,
        y_xy_tr: Optional[np.ndarray],
        X_va_raw: np.ndarray,
        y_bin_va: np.ndarray,
        y_2cls_va: np.ndarray,
        y_s8_va: np.ndarray,
        y_xy_va: Optional[np.ndarray],
        *,
        epochs: int = 75,
        batch_size: int = 64,
        lr: float = 4e-3,
        weight_decay: float = 5e-4,
        w_bin: float = 1.0,
        w_2cls: float = 0.6,
        w_s8: float = 0.7,
        w_xy: float = 0.8,
        seed: int = 42,
        X_extra_tr: Optional[np.ndarray] = None,
        X_extra_va: Optional[np.ndarray] = None,
    ) -> List[Dict[str, float]]:
        """Train via pure-NumPy Adam + cosine LR with `best_val_loss` checkpointing."""
        X_tr_v = self._validate_ring_input(X_tr_raw, "X_tr_raw")
        X_va_v = self._validate_ring_input(X_va_raw, "X_va_raw")
        ex_tr = self._validate_extra_2cls(X_extra_tr, X_tr_v.shape[0])
        ex_va = self._validate_extra_2cls(X_extra_va, X_va_v.shape[0])
        epochs_i = _validate_pos_int(epochs, "epochs")
        bs_i = _validate_pos_int(batch_size, "batch_size")

        rng = np.random.default_rng(seed)
        self.input_scale = float(1.0 / max(float(np.std(X_tr_v)), 1e-12))
        Xtr = X_tr_v * self.input_scale
        Xva = X_va_v * self.input_scale

        yb_tr = np.asarray(y_bin_tr)
        yc_tr = np.asarray(y_2cls_tr)
        yb_va = np.asarray(y_bin_va)
        yc_va = np.asarray(y_2cls_va)
        ys_va = np.asarray(y_s8_va)

        pos_wb = float(max(int(np.sum(yb_tr == 0)), 1) / max(int(np.sum(yb_tr == 1)), 1))
        mc_tr = (yb_tr == 1) & (yc_tr >= 0)
        pos_wc = float(
            max(int(np.sum(yc_tr[mc_tr] == 0)), 1) / max(int(np.sum(yc_tr[mc_tr] == 1)), 1)
        )

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_val_loss = float("inf")
        best_params = self.get_params()
        history: List[Dict[str, float]] = []
        N = Xtr.shape[0]
        ma_va = yb_va == 1
        mc_va = ma_va & (yc_va >= 0)

        for ep in range(1, epochs_i + 1):
            lr_t = lr * (
                0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs_i, 1)))
            )
            perm = rng.permutation(N)
            ep_losses = {"total": 0.0, "bin": 0.0, "2cls": 0.0, "s8": 0.0, "xy": 0.0}
            n_b = 0
            for start in range(0, N, bs_i):
                bi = perm[start : start + bs_i]
                yxy_b = y_xy_tr[bi] if (self.include_xy and y_xy_tr is not None) else None
                ex_b = ex_tr[bi] if ex_tr is not None else None
                _, grads, ldict = self.loss_and_grads(
                    Xtr[bi],
                    yb_tr[bi],
                    yc_tr[bi],
                    y_s8_tr[bi],
                    yxy_b,
                    X_extra=ex_b,
                    w_bin=w_bin,
                    w_2cls=w_2cls,
                    w_s8=w_s8,
                    w_xy=w_xy,
                    pos_weight_bin=pos_wb,
                    pos_weight_2cls=pos_wc,
                    weight_decay=weight_decay,
                )
                for lk in ep_losses:
                    ep_losses[lk] += ldict[lk]
                n_b += 1
                step += 1
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.params:
                    m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                    self.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

            vl, _, vld = self.loss_and_grads(
                Xva,
                yb_va,
                yc_va,
                ys_va,
                y_xy_va if self.include_xy else None,
                X_extra=ex_va,
                w_bin=w_bin,
                w_2cls=w_2cls,
                w_s8=w_s8,
                w_xy=w_xy,
                pos_weight_bin=1.0,
                pos_weight_2cls=1.0,
                weight_decay=0.0,
            )
            vp, _ = self.forward_cache(Xva, X_extra=ex_va)
            p_b = _sigmoid(vp["bin"])
            val_auroc = _roc_auc_binary(yb_va, p_b)
            val_s8 = (
                float(np.mean(np.argmax(_softmax(vp["s8"][ma_va], axis=1), axis=1) == ys_va[ma_va]))
                if np.any(ma_va)
                else float("nan")
            )
            val_bal2 = (
                _balanced_accuracy_binary(
                    yc_va[mc_va], (_sigmoid(vp["2cls"][mc_va]) >= 0.5).astype(int)
                )
                if np.any(mc_va)
                else float("nan")
            )
            val_pe = (
                float(np.median(np.linalg.norm(vp["xy"][ma_va] - y_xy_va[ma_va], axis=1)))
                if (self.include_xy and y_xy_va is not None and np.any(ma_va))
                else float("nan")
            )
            if vl < best_val_loss:
                best_val_loss = vl
                best_params = self.get_params()
            history.append(
                {
                    "epoch": float(ep),
                    "train_loss": ep_losses["total"] / max(n_b, 1),
                    "val_loss": float(vl),
                    "val_auroc": val_auroc,
                    "val_sec8": val_s8,
                    "val_bal2": val_bal2,
                    "val_pe_r": val_pe,
                    "val_l_bin": vld["bin"],
                    "val_l_s8": vld["s8"],
                    "val_l_2cls": vld["2cls"],
                    "val_l_xy": vld["xy"],
                }
            )
        self.params = best_params
        return history


# ---------------------------------------------------------------------------
# Multi-Shape Specificity Calibration & Threshold Diagnostics
# ---------------------------------------------------------------------------


def conformal_quantile(scores_null: np.ndarray, alpha: float = 0.05) -> float:
    """Finite-sample split-conformal quantile: `ceil((n + 1) * (1 - alpha))`-th order stat.

    For `scores_null` sorted ascending (`s[0] <= ... <= s[n-1]`):
      - `k = ceil((n + 1) * (1 - alpha))` (1-indexed).
      - Returns `s[-1]` if `k >= n`, `s[0]` if `k <= 1`, else `s[k - 1]`.
    """
    a = _validate_alpha(alpha)
    s = np.sort(_validate_real_array(scores_null, "scores_null", ndim=1).astype(np.float64))
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - a)))
    if k >= n:
        return float(s[-1])
    if k <= 1:
        return float(s[0])
    return float(s[k - 1])


def fit_null_thresholds(
    null_scores: np.ndarray,
    null_shape_ids: Any,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Fit `val_th_95`, `conformal_95`, and `shape_max95_Mval` strictly on validation nulls.

    Note: The keys retain the canonical `*_95` names from Opsi C (`68bb7e0`) and `cb3ac82`,
    evaluated at quantile `1 - alpha` (default `alpha=0.05` -> `0.95` target specificity).
    Always fit on validation-split nulls disjoint from test shapes/sessions.
    """
    a = _validate_alpha(alpha)
    scores = _validate_real_array(null_scores, "null_scores", ndim=1).astype(np.float64)
    sids = _validate_shape_ids(null_shape_ids, len(scores), "null_shape_ids")
    q = 1.0 - a
    n = len(scores)
    k_conf = int(np.ceil((n + 1) * q))

    unique_sids = np.unique(sids)
    per_shape_q: Dict[str, float] = {}
    per_shape_n: Dict[str, int] = {}
    for sid in unique_sids:
        sub = scores[sids == sid]
        key = str(sid)
        per_shape_q[key] = float(np.quantile(sub, q))
        per_shape_n[key] = int(len(sub))

    val_th = float(np.quantile(scores, q))
    conf_th = conformal_quantile(scores, alpha=a)
    shape_max_th = float(max(per_shape_q.values()))

    return {
        "alpha": a,
        "target_spec": float(q),
        "val_th_95": val_th,
        "conformal_95": conf_th,
        "shape_max95_Mval": shape_max_th,
        "n_null": int(n),
        "n_shapes": int(len(unique_sids)),
        "conformal_rank_k": k_conf,
        "conformal_saturated": bool(k_conf >= n),
        "per_shape_quantiles": per_shape_q,
        "per_shape_counts": per_shape_n,
        "null_score_summary": _score_summary(scores),
    }


def evaluate_threshold_diagnostics(
    pos_scores: np.ndarray,
    neg_scores: np.ndarray,
    threshold: float,
    neg_shape_ids: Any = None,
    *,
    return_raw_scores: bool = False,
) -> Dict[str, Any]:
    """Evaluate `spec`, `recall`, per-shape `spec`, and score summaries at `threshold`.

    Decision rule matches `stage3d_multi_anatomy_3d_fvm_check`:
      - Predicted positive iff `score >= threshold` (`recall = P(pos >= th)`).
      - Predicted negative iff `score <  threshold` (`spec   = P(neg <  th)`).

    Set `return_raw_scores=True` to include raw `pos`/`neg` score copies in the output dict,
    preventing `INCONCLUSIVE_NO_SAVED_LOGITS` gaps in future threshold-collapse diagnostics.
    """
    if isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, numbers.Real):
        raise ValueError(f"threshold must be a finite real number, got {threshold!r}")
    th = float(threshold)
    if not np.isfinite(th):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    if not isinstance(return_raw_scores, (bool, np.bool_)):
        raise ValueError(f"return_raw_scores must be a bool, got {return_raw_scores!r}")

    pos = _validate_real_array(pos_scores, "pos_scores", ndim=1).astype(np.float64)
    neg = _validate_real_array(neg_scores, "neg_scores", ndim=1).astype(np.float64)

    per_shape_spec: Optional[Dict[str, float]] = None
    per_shape_counts: Optional[Dict[str, int]] = None
    if neg_shape_ids is not None:
        sids = _validate_shape_ids(neg_shape_ids, len(neg), "neg_shape_ids")
        per_shape_spec = {}
        per_shape_counts = {}
        for sid in np.unique(sids):
            sub = neg[sids == sid]
            key = str(sid)
            per_shape_spec[key] = float(np.mean(sub < th))
            per_shape_counts[key] = int(len(sub))

    recall = float(np.mean(pos >= th))
    spec = float(np.mean(neg < th))
    y_all = np.concatenate([np.ones(len(pos), dtype=np.int64), np.zeros(len(neg), dtype=np.int64)])
    s_all = np.concatenate([pos, neg])

    out: Dict[str, Any] = {
        "threshold": th,
        "recall": recall,
        "spec": spec,
        "fpr": float(1.0 - spec),
        "auroc": _roc_auc_binary(y_all, s_all),
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "pos_score_summary": _score_summary(pos),
        "neg_score_summary": _score_summary(neg),
        "per_shape_spec": per_shape_spec,
        "per_shape_counts": per_shape_counts,
    }
    if return_raw_scores:
        out["raw_pos_scores"] = pos.copy()
        out["raw_neg_scores"] = neg.copy()
    return out


def _validate_unit_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a real float in [0, 1], got {val!r}")
    fval = float(val)
    if not np.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
    return fval


def _validate_shape_tuple(shape: Any, name: str) -> Tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or len(shape) == 0:
        raise ValueError(f"{name} must be a non-empty tuple/list of positive ints, got {shape!r}")
    dims: List[int] = []
    for i, d in enumerate(shape):
        dims.append(_validate_pos_int(d, f"{name}[{i}]"))
    return tuple(dims)


def _int8_sim_bin_logits(
    model: SharedEquivCircCNN,
    X_raw: np.ndarray,
    qparams: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> np.ndarray:
    """Compute exact pre-sigmoid binary logits matching `model.forward_int8_sim`."""
    Xr = model._validate_ring_input(X_raw, "X_raw")
    qp = model.quantize_int8_sim() if qparams is None else qparams
    if not isinstance(qp, Mapping):
        raise ValueError(f"qparams must be a mapping when provided, got {type(qp).__name__}")
    expected_wkeys = {wk for wk, _ in model._quant_pairs()}
    if set(qp.keys()) != expected_wkeys:
        raise ValueError(
            f"qparams keys mismatch: expected {sorted(expected_wkeys)}, "
            f"got {sorted(qp.keys())}"
        )

    Xs = (Xr * model.input_scale).astype(np.float32)
    B = Xs.shape[0]
    ob = np.empty((B,), dtype=np.float32)

    def _conv_q(
        x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> np.ndarray:
        Wq, sW, b = qe
        k, c_in, c_out = Wq.shape
        pad = k // 2
        xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
        cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
        cq, sA = _quant_sym_int8_tensor(cols)
        acc = cq.astype(np.int32) @ Wq.reshape(k * c_in, c_out).astype(np.int32)
        return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

    def _lin_q(
        x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray], relu: bool
    ) -> np.ndarray:
        Wq, sW, b = qe
        xq, sA = _quant_sym_int8_tensor(x_f)
        acc = xq.astype(np.int32) @ Wq.astype(np.int32)
        y = acc.astype(np.float32) * (sA * sW) + b
        return np.maximum(y, 0.0) if relu else y

    for n in range(B):
        a1 = _conv_q(Xs[n], qp["W1"])
        a2 = _conv_q(a1, qp["W2"])
        fp = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
        ob[n] = _lin_q(_lin_q(fp, qp["Wb1"], True), qp["Wb2"], False)[0, 0]
    return ob.astype(np.float64)


def audit_zero_and_white_noise_fpr(
    model: SharedEquivCircCNN,
    thresholds: Mapping[str, float],
    input_shape: Optional[Tuple[int, ...]] = None,
    noise_std: float = 0.0,
    n_samples: int = 200,
    seed: int = 42,
    preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    use_int8_sim: bool = False,
    fpr_warn_level: float = 0.10,
    prob_zero_warn: float = 0.50,
    *,
    qparams: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """Audit a trained `SharedEquivCircCNN` for zero-input and white-noise false-positive bias.

    Background & design rationale (from `af0f01a` and `552e9c6`, `3D_PARAMETRIC_4LAYER_FVM_CEM`
    `5.0 mm`):
      - Under `H0_r32 @ 78 dB`, mismatched `M_train` nulls exceeded lesion norms while matched
        `test_ID` nulls fell near the white-noise floor, causing an inverted low-norm bias
        boundary (`logit(0) = +1.9977 / +3.2467`, `white78 FPR = 0.970 / 1.000`).
      - Multi-anatomy `Ens_M_r32` restored `cb3ac82` `test_ID` specificity (`0.94875 / 0.93375`)
        but retained latent zero-input bias (`prob_zero = 0.77950 / 0.65369`,
        `white78 FPR = 0.640 / 0.850`).
      - Follow-up ablation (`552e9c6`) verified that `SharedEquivCircCNN.fit()` already uses
        `1:1` balanced binary BCE (`pos_wb` at line 837), so `3:1` class imbalance accounts for
        `0%` of the positive `logit(0)`. Feature-wise `StandardScaler` + white-noise anchors
        lowered `white78` FPR on `Ens_M_r32` at an `OOD_thick` tradeoff (`bal2 -4.05..-4.31 pp`,
        `Rc_s -6.83..-11.42 pp`). Keep `C0` defaults (`pos_wb` balanced, `normalize_l2=False`)
        and pair `Ens_M_r32` + `shape_max95_Mval` with this diagnostic gate.

    Behavior:
      - Zero-input probe always evaluates an exact raw zero ring tensor `(1, 16, model.C_in)`
        directly through `model` (bypassing `preprocess_fn`) so `logit_zero` / `prob_zero` match
        `af0f01a` and `552e9c6`.
      - White-noise probe draws `rng.normal(0.0, noise_std, size=(n_samples, *input_shape))`,
        applies optional `preprocess_fn` (for `P_perp`, scalers, `make_ring_tensor`, etc.),
        validates the resulting `(n_samples, 16, model.C_in)` tensor, and reports JSON-serializable
        logit/probability summaries and per-threshold FPR (`P(prob >= th)`).
      - When `use_int8_sim=True`, inference uses `int32` accumulators (`SIMULATED_INT8_EVAL`,
        NOT physical MCU output).
    """
    if not isinstance(model, SharedEquivCircCNN):
        raise TypeError(f"model must be a SharedEquivCircCNN instance, got {type(model).__name__}")
    if not isinstance(thresholds, Mapping) or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty mapping of {name: float in [0, 1]}")

    validated_thresholds: Dict[str, float] = {}
    for k, v in thresholds.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"threshold names must be non-empty strings, got {k!r}")
        validated_thresholds[k] = _validate_unit_float(v, f"thresholds[{k!r}]")

    if input_shape is None:
        shape_t: Tuple[int, ...] = (16, model.C_in)
    else:
        shape_t = _validate_shape_tuple(input_shape, "input_shape")

    if isinstance(noise_std, (bool, np.bool_)) or not isinstance(noise_std, numbers.Real):
        raise ValueError(f"noise_std must be a finite real float >= 0, got {noise_std!r}")
    noise_std_f = float(noise_std)
    if not np.isfinite(noise_std_f) or noise_std_f < 0.0:
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")

    n_samples_i = _validate_pos_int(n_samples, "n_samples")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    seed_i = int(seed)

    if preprocess_fn is not None and not callable(preprocess_fn):
        raise ValueError(f"preprocess_fn must be callable or None, got {type(preprocess_fn).__name__}")
    if preprocess_fn is None and shape_t != (16, model.C_in):
        raise ValueError(
            f"input_shape must be (16, {model.C_in}) when preprocess_fn is None, got {shape_t}"
        )

    if not isinstance(use_int8_sim, (bool, np.bool_)):
        raise ValueError(f"use_int8_sim must be a bool, got {use_int8_sim!r}")
    use_i8 = bool(use_int8_sim)

    fpr_warn_f = _validate_unit_float(fpr_warn_level, "fpr_warn_level")
    prob_zero_warn_f = _validate_unit_float(prob_zero_warn, "prob_zero_warn")

    if (
        isinstance(model.input_scale, (bool, np.bool_))
        or not isinstance(model.input_scale, numbers.Real)
        or not np.isfinite(float(model.input_scale))
        or float(model.input_scale) <= 0.0
    ):
        raise ValueError(f"model.input_scale must be finite and > 0, got {model.input_scale!r}")

    # 1. Raw zero-input probe (bypasses preprocess_fn to match af0f01a / 552e9c6 logit(0))
    X_zero = np.zeros((1, 16, model.C_in), dtype=np.float64)
    ex_zero = (
        np.zeros((1, model.extra_2cls_dim), dtype=np.float64)
        if model.extra_2cls_dim > 0
        else None
    )
    qp: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None
    if use_i8:
        qp = model.quantize_int8_sim() if qparams is None else qparams
        logit_zero_arr = _int8_sim_bin_logits(model, X_zero, qp)
    else:
        outs_zero, _ = model.forward_cache(X_zero * model.input_scale, X_extra=ex_zero)
        logit_zero_arr = np.asarray(outs_zero["bin"], dtype=np.float64)
    logit_zero = float(logit_zero_arr[0])
    prob_zero = float(_sigmoid(logit_zero_arr)[0])

    # 2. Seeded Gaussian white-noise probe
    rng = np.random.default_rng(seed_i)
    X_raw_wn = rng.normal(0.0, noise_std_f, size=(n_samples_i, *shape_t))
    X_wn_in = preprocess_fn(X_raw_wn) if preprocess_fn is not None else X_raw_wn
    X_wn = model._validate_ring_input(X_wn_in, "preprocessed white noise")
    if X_wn.shape[0] != n_samples_i:
        raise ValueError(
            f"preprocess_fn must preserve batch size {n_samples_i}, got {X_wn.shape[0]}"
        )

    if use_i8:
        wn_logits = _int8_sim_bin_logits(model, X_wn, qp)
    else:
        ex_wn = (
            np.zeros((n_samples_i, model.extra_2cls_dim), dtype=np.float64)
            if model.extra_2cls_dim > 0
            else None
        )
        outs_wn, _ = model.forward_cache(X_wn * model.input_scale, X_extra=ex_wn)
        wn_logits = np.asarray(outs_wn["bin"], dtype=np.float64)
    wn_probs = _sigmoid(wn_logits)

    wn_logit_sum = _score_summary(wn_logits)
    wn_logit_sum["p50"] = wn_logit_sum["med"]
    wn_prob_sum = _score_summary(wn_probs)
    wn_prob_sum["p50"] = wn_prob_sum["med"]

    fpr_by_th: Dict[str, float] = {
        name: float(np.mean(wn_probs >= th)) for name, th in validated_thresholds.items()
    }
    flagged = bool((prob_zero >= prob_zero_warn_f) or any(v > fpr_warn_f for v in fpr_by_th.values()))

    return {
        "logit_zero": logit_zero,
        "prob_zero": prob_zero,
        "noise_std": noise_std_f,
        "n_samples": n_samples_i,
        "seed": seed_i,
        "input_shape": list(shape_t),
        "use_int8_sim": use_i8,
        "sim_eval_scope": SIMULATED_INT8_EVAL_TAG if use_i8 else "FP64_EVAL",
        "white_noise_logit_summary": wn_logit_sum,
        "white_noise_prob_summary": wn_prob_sum,
        "white_noise_fpr": fpr_by_th,
        "fpr_warn_level": fpr_warn_f,
        "prob_zero_warn": prob_zero_warn_f,
        "flagged": flagged,
    }


def fit_w3a_wn_q95_max_threshold(
    model: SharedEquivCircCNN,
    null_scores: np.ndarray,
    null_shape_ids: Any,
    noise_std: float,
    *,
    alpha: float = 0.05,
    wn_cal_n: int = 500,
    cal_seed: int = 55042,
    use_int8_sim: bool = True,
    qparams: Optional[Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    input_shape: Optional[Tuple[int, ...]] = None,
    disjoint_from_seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Opt-in `W3a_wn_q95_max` calibration: `max(conformal_95(va_null), Q_{1-alpha}(wn_cal))`.

    Addresses high tail variance of `np.quantile(va_null, 0.95)` on small validation null sets
    (e.g., `n=64`, `Beta(4.15, 60.85)`, `P(FPR > 10%) = 12.04%`) with **0 extra model bytes**
    and **0 extra runtime MACs**.

    Uses an explicit calibration RNG seed (`cal_seed`) disjoint from training and evaluation
    white-noise audit seeds (`disjoint_from_seeds` enforces non-collision programmatically).
    Existing `fit_null_thresholds(...)` defaults remain completely unchanged.
    """
    if not isinstance(model, SharedEquivCircCNN):
        raise TypeError(f"model must be a SharedEquivCircCNN instance, got {type(model).__name__}")
    a = _validate_alpha(alpha)
    base_ths = fit_null_thresholds(null_scores, null_shape_ids, alpha=a)

    if isinstance(noise_std, (bool, np.bool_)) or not isinstance(noise_std, numbers.Real):
        raise ValueError(f"noise_std must be a finite real float >= 0, got {noise_std!r}")
    noise_std_f = float(noise_std)
    if not np.isfinite(noise_std_f) or noise_std_f < 0.0:
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")

    wn_cal_n_i = _validate_pos_int(wn_cal_n, "wn_cal_n")
    if isinstance(cal_seed, (bool, np.bool_)) or not isinstance(cal_seed, numbers.Integral) or int(cal_seed) < 0:
        raise ValueError(f"cal_seed must be a non-negative integer, got {cal_seed!r}")
    cal_seed_i = int(cal_seed)

    if disjoint_from_seeds is not None:
        forbidden: List[int] = []
        for idx, s in enumerate(disjoint_from_seeds):
            if isinstance(s, (bool, np.bool_)) or not isinstance(s, numbers.Integral) or int(s) < 0:
                raise ValueError(f"disjoint_from_seeds[{idx}] must be a non-negative integer, got {s!r}")
            forbidden.append(int(s))
        if cal_seed_i in forbidden:
            raise ValueError(
                f"cal_seed={cal_seed_i} must be disjoint from training/eval seeds {forbidden}"
            )

    if not isinstance(use_int8_sim, (bool, np.bool_)):
        raise ValueError(f"use_int8_sim must be a bool, got {use_int8_sim!r}")
    use_i8 = bool(use_int8_sim)

    if preprocess_fn is not None and not callable(preprocess_fn):
        raise ValueError(f"preprocess_fn must be callable or None, got {type(preprocess_fn).__name__}")
    if input_shape is None:
        shape_t: Tuple[int, ...] = (16, model.C_in)
    else:
        shape_t = _validate_shape_tuple(input_shape, "input_shape")
    if preprocess_fn is None and shape_t != (16, model.C_in):
        raise ValueError(
            f"input_shape must be (16, {model.C_in}) when preprocess_fn is None, got {shape_t}"
        )

    rng_cal = np.random.default_rng(cal_seed_i)
    X_raw_cal = rng_cal.normal(0.0, noise_std_f, size=(wn_cal_n_i, *shape_t))
    X_cal_in = preprocess_fn(X_raw_cal) if preprocess_fn is not None else X_raw_cal
    X_cal = model._validate_ring_input(X_cal_in, "preprocessed calibration white noise")
    if X_cal.shape[0] != wn_cal_n_i:
        raise ValueError(
            f"preprocess_fn must preserve batch size {wn_cal_n_i}, got {X_cal.shape[0]}"
        )

    if use_i8:
        qp = model.quantize_int8_sim() if qparams is None else qparams
        wn_logits = _int8_sim_bin_logits(model, X_cal, qp)
    else:
        ex_cal = (
            np.zeros((wn_cal_n_i, model.extra_2cls_dim), dtype=np.float64)
            if model.extra_2cls_dim > 0
            else None
        )
        outs_cal, _ = model.forward_cache(X_cal * model.input_scale, X_extra=ex_cal)
        wn_logits = np.asarray(outs_cal["bin"], dtype=np.float64)
    wn_probs = _sigmoid(wn_logits)

    q = 1.0 - a
    th_conf = float(base_ths["conformal_95"])
    th_wn_cal = float(np.quantile(wn_probs, q))
    th_w3a = float(max(th_conf, th_wn_cal))
    if th_wn_cal > th_conf:
        binding = "wn_cal_q95"
    elif th_conf > th_wn_cal:
        binding = "conformal_95"
    else:
        binding = "tie"

    return {
        "policy": "w3a_wn_q95_max",
        "alpha": a,
        "target_spec": float(q),
        "threshold": th_w3a,
        "val_th_95": float(base_ths["val_th_95"]),
        "conformal_95": th_conf,
        "shape_max95_Mval": float(base_ths["shape_max95_Mval"]),
        "wn_cal_q95": th_wn_cal,
        "binding_source": binding,
        "wn_cal_n": wn_cal_n_i,
        "cal_seed": cal_seed_i,
        "noise_std": noise_std_f,
        "use_int8_sim": use_i8,
        "sim_eval_scope": SIMULATED_INT8_EVAL_TAG if use_i8 else "FP64_EVAL",
        "wn_cal_prob_summary": _score_summary(wn_probs),
        "extra_model_bytes": 0,
        "extra_runtime_macs": 0,
        "base_thresholds": base_ths,
    }
