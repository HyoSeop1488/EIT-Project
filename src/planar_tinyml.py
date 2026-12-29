"""Compact pure-NumPy multi-head TinyML model for Planar 4x4 EIT patches.

Designed for single-sided surface probes (`sensor_type="planar_4x4"`) where 1D
circular rotation symmetry does NOT apply. Exposes the exact same calibration &
audit interface as `SharedEquivCircCNN` (`fit_null_thresholds`,
`evaluate_threshold_diagnostics`, `audit_zero_and_white_noise_fpr`).

Outputs:
  - `bin`:    logit (Normal vs Anomaly)
  - `cls2`:   logit (0=Resistive/Clot/Air vs 1=Conductive/Tumor/Fluid)
  - `quad4`:  4 logits (2x2 quadrants underneath the 4x4 patch)
  - `uvd`:    3 continuous coords (u_norm, v_norm in [-1,1], depth_norm in [0,1])

Scope tags:
  - `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`.
"""

from __future__ import annotations

import numbers
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    _roc_auc_binary,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-30)


def _quant_sym_int8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    mx = float(np.max(np.abs(w)))
    if mx <= 1e-30:
        return np.zeros_like(w, dtype=np.float64), 1.0
    scale = mx / 127.0
    q = np.clip(np.round(w / scale), -127, 127)
    return q * scale, scale


class TinyPlanarMLP:
    """Shared-trunk pure-NumPy MLP for planar 4x4 fdEIT (`ESTIMATED_INT8_BYTES`)."""

    def __init__(self, d_in: int, h1: int = 24, h2: int = 16, seed: int = 42) -> None:
        self.d_in = int(d_in)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.d_out = 1 + 1 + 4 + 3  # bin(1), cls2(1), quad4(4), uvd(3)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, h1))
        self.b1 = np.zeros(h1, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2))
        self.b2 = np.zeros(h2, dtype=np.float64)
        self.W3 = rng.normal(0.0, np.sqrt(1.0 / h2), size=(h2, self.d_out))
        self.b3 = np.zeros(self.d_out, dtype=np.float64)

        self.in_scale = 1.0

    def _split_out(self, z: np.ndarray, *, return_probs: bool = False) -> Dict[str, np.ndarray]:
        bin_out = _sigmoid(z[:, 0]) if return_probs else z[:, 0]
        cls2_out = _sigmoid(z[:, 1]) if return_probs else z[:, 1]
        return {
            "bin": bin_out,
            "2cls": cls2_out,
            "quad4": z[:, 2:6],
            "uvd": np.concatenate([np.tanh(z[:, 6:8]), _sigmoid(z[:, 8:9])], axis=1),
        }

    def forward(
        self,
        X: np.ndarray,
        *,
        int8_sim: bool = False,
        return_probs: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Forward pass. Default `return_probs=False` returns raw logits for `bin` and `2cls`."""
        if not isinstance(return_probs, (bool, np.bool_)):
            raise ValueError(f"return_probs must be a bool, got {return_probs!r}")
        Xs = np.asarray(X, dtype=np.float64) / self.in_scale
        if int8_sim:
            W1, _ = _quant_sym_int8(self.W1)
            W2, _ = _quant_sym_int8(self.W2)
            W3, _ = _quant_sym_int8(self.W3)
        else:
            W1, W2, W3 = self.W1, self.W2, self.W3
        a1 = np.maximum(0.0, Xs @ W1 + self.b1)
        a2 = np.maximum(0.0, a1 @ W2 + self.b2)
        z = a2 @ W3 + self.b3
        return self._split_out(z, return_probs=bool(return_probs))

    def forward_int8_sim(
        self,
        X: np.ndarray,
        *,
        return_probs: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Simulated int8-weight forward pass (`SIMULATED_INT8_EVAL`).

        Note: returns raw logits for `bin` and `2cls` unless `return_probs=True` (unlike
        `SharedEquivCircCNN.forward_int8_sim`, which always returns sigmoid probabilities).
        """
        return self.forward(X, int8_sim=True, return_probs=return_probs)

    def estimate_int8_bytes_and_macs(self) -> Dict[str, int | str]:
        w_cnt = self.d_in * self.h1 + self.h1 * self.h2 + self.h2 * self.d_out
        b_cnt = self.h1 + self.h2 + self.d_out
        # 1 byte/weight + 4 bytes/bias + small scale header
        est_bytes = w_cnt + 4 * b_cnt + 32
        macs = w_cnt
        return {
            "est_int8_bytes_4head": int(est_bytes),
            "macs_4head_worst": int(macs),
            "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
            "eval_scope": SIMULATED_INT8_EVAL_TAG,
        }

    def get_params(self) -> Dict[str, np.ndarray | float]:
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
            "W3": self.W3.copy(),
            "b3": self.b3.copy(),
            "in_scale": float(self.in_scale),
        }

    def set_params(self, state: Dict[str, np.ndarray | float]) -> None:
        self.W1 = np.asarray(state["W1"], dtype=np.float64).copy()
        self.b1 = np.asarray(state["b1"], dtype=np.float64).copy()
        self.W2 = np.asarray(state["W2"], dtype=np.float64).copy()
        self.b2 = np.asarray(state["b2"], dtype=np.float64).copy()
        self.W3 = np.asarray(state["W3"], dtype=np.float64).copy()
        self.b3 = np.asarray(state["b3"], dtype=np.float64).copy()
        self.in_scale = float(state["in_scale"])

    def fit(
        self,
        X_tr: np.ndarray,
        y_bin_tr: np.ndarray,
        y_2cls_tr: np.ndarray,
        y_q4_tr: np.ndarray,
        y_uvd_tr: np.ndarray,
        X_va: np.ndarray,
        y_bin_va: np.ndarray,
        *,
        epochs: int = 80,
        batch_size: int = 32,
        lr: float = 5e-3,
        wd: float = 1e-4,
        w_2cls: float = 0.6,
        w_q4: float = 0.8,
        w_uvd: float = 1.0,
        early_stop_metric: str = "val_loss",
        seed: int = 42,
    ) -> Dict[str, float | int | str]:
        if early_stop_metric not in ("val_loss", "val_auroc"):
            raise ValueError(
                f"early_stop_metric must be 'val_loss' or 'val_auroc', got {early_stop_metric!r}"
            )
        rng = np.random.default_rng(seed)
        X_tr = np.asarray(X_tr, dtype=np.float64)
        X_va = np.asarray(X_va, dtype=np.float64)
        y_bin_va_f = np.asarray(y_bin_va, dtype=np.float64)
        # Scale inputs cleanly by RMS (ZERO mean subtraction / ZERO unit-L2 per af0f01a!)
        rms = float(np.sqrt(np.mean(X_tr ** 2)))
        self.in_scale = max(rms, 1e-12)
        Xs = X_tr / self.in_scale

        N = Xs.shape[0]
        y_bin = np.asarray(y_bin_tr, dtype=np.float64)
        y_2 = np.asarray(y_2cls_tr, dtype=np.int64)
        y_q4 = np.asarray(y_q4_tr, dtype=np.int64)
        y_uvd = np.asarray(y_uvd_tr, dtype=np.float64)

        # Balanced BCE class weights (matching src/circ_cnn_shared.py C0)
        n_pos = max(float(np.sum(y_bin == 1)), 1.0)
        n_neg = max(float(np.sum(y_bin == 0)), 1.0)
        w_pos = 0.5 * N / n_pos
        w_neg = 0.5 * N / n_neg

        params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t_adam = 0

        best_score = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        best_state = self.get_params()

        for ep in range(epochs):
            perm = rng.permutation(N)
            for s in range(0, N, batch_size):
                idx = perm[s : s + batch_size]
                xb = Xs[idx]
                B = float(len(idx))
                z1 = xb @ self.W1 + self.b1
                a1 = np.maximum(0.0, z1)
                z2 = a1 @ self.W2 + self.b2
                a2 = np.maximum(0.0, z2)
                zo = a2 @ self.W3 + self.b3

                dzo = np.zeros_like(zo)

                # Head 1: Binary balanced BCE
                yb = y_bin[idx]
                pb = _sigmoid(zo[:, 0])
                wb = np.where(yb > 0.5, w_pos, w_neg)
                dzo[:, 0] = wb * (pb - yb) / B

                # Head 2: Balanced 2-Class BCE (resistive=0 vs conductive=1)
                m2 = y_2[idx] >= 0
                if w_2cls > 0.0 and np.any(m2):
                    y2 = y_2[idx][m2].astype(np.float64)
                    p2 = _sigmoid(zo[m2, 1])
                    n2_pos = max(float(np.sum(y2 > 0.5)), 1.0)
                    n2_neg = max(float(np.sum(y2 < 0.5)), 1.0)
                    w2 = np.where(y2 > 0.5, 0.5 * len(y2) / n2_pos, 0.5 * len(y2) / n2_neg) if (np.any(y2 > 0.5) and np.any(y2 < 0.5)) else 1.0
                    dzo[m2, 1] = w_2cls * w2 * (p2 - y2) / float(np.sum(m2))

                # Head 3: Quad4 cross-entropy
                mq = (y_q4[idx] >= 0) & (y_q4[idx] < 4)
                if w_q4 > 0.0 and np.any(mq):
                    pq = _softmax(zo[mq, 2:6])
                    tq = y_q4[idx][mq]
                    pq[np.arange(len(tq)), tq] -= 1.0
                    dzo[mq, 2:6] = w_q4 * pq / float(np.sum(mq))

                # Head 4: (u, v, depth) smooth MSE
                mp = yb > 0.5
                if w_uvd > 0.0 and np.any(mp):
                    nm = float(np.sum(mp))
                    uv_hat = np.tanh(zo[mp, 6:8])
                    uv_err = uv_hat - y_uvd[idx][mp, :2]
                    dzo[mp, 6:8] = (2.0 * w_uvd / (3.0 * nm)) * uv_err * (1.0 - uv_hat ** 2)
                    dp_hat = _sigmoid(zo[mp, 8])
                    dp_err = dp_hat - y_uvd[idx][mp, 2]
                    dzo[mp, 8] = (2.0 * w_uvd / (3.0 * nm)) * dp_err * dp_hat * (1.0 - dp_hat)

                gW3 = a2.T @ dzo + wd * self.W3
                gb3 = np.sum(dzo, axis=0)
                da2 = (dzo @ self.W3.T) * (z2 > 0.0)
                gW2 = a1.T @ da2 + wd * self.W2
                gb2 = np.sum(da2, axis=0)
                da1 = (da2 @ self.W2.T) * (z1 > 0.0)
                gW1 = xb.T @ da1 + wd * self.W1
                gb1 = np.sum(da1, axis=0)

                grads = [gW1, gb1, gW2, gb2, gW3, gb3]
                t_adam += 1
                b1a, b2a, eps = 0.9, 0.999, 1e-8
                for k in range(6):
                    m[k] = b1a * m[k] + (1.0 - b1a) * grads[k]
                    v[k] = b2a * v[k] + (1.0 - b2a) * (grads[k] ** 2)
                    mh = m[k] / (1.0 - b1a ** t_adam)
                    vh = v[k] / (1.0 - b2a ** t_adam)
                    params[k] -= lr * mh / (np.sqrt(vh) + eps)

            # Checkpoint selection strictly on validation split
            if early_stop_metric == "val_loss":
                va_out = self.forward(X_va, int8_sim=False)
                va_p = np.clip(_sigmoid(va_out["bin"]), 1e-12, 1.0 - 1e-12)
                va_loss = float(
                    -np.mean(
                        y_bin_va_f * np.log(va_p) + (1.0 - y_bin_va_f) * np.log(1.0 - va_p)
                    )
                )
                if va_loss < best_val_loss:
                    best_val_loss = va_loss
                    best_score = float(_roc_auc_binary(y_bin_va, va_out["bin"]))
                    best_epoch = ep + 1
                    best_state = self.get_params()
            elif (ep + 1) % 5 == 0 or ep == epochs - 1:
                va_out = self.forward(X_va, int8_sim=False)
                auroc = float(_roc_auc_binary(y_bin_va, va_out["bin"]))
                if auroc >= best_score:
                    best_score = auroc
                    va_p = np.clip(_sigmoid(va_out["bin"]), 1e-12, 1.0 - 1e-12)
                    best_val_loss = float(
                        -np.mean(
                            y_bin_va_f * np.log(va_p) + (1.0 - y_bin_va_f) * np.log(1.0 - va_p)
                        )
                    )
                    best_epoch = ep + 1
                    best_state = self.get_params()

        self.set_params(best_state)
        return {
            "best_val_auroc": float(best_score),
            "best_val_loss": float(best_val_loss),
            "best_epoch": int(best_epoch),
            "early_stop_metric": early_stop_metric,
        }


def _validate_unit_float_local(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a real float in [0, 1], got {val!r}")
    fval = float(val)
    if not np.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
    return fval


def _validate_pos_int_local(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= 1, got {val!r}")
    ival = int(val)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}")
    return ival


def _validate_shape_tuple_local(shape: Any, name: str) -> Tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or len(shape) == 0:
        raise ValueError(f"{name} must be a non-empty tuple/list of positive ints, got {shape!r}")
    dims: List[int] = [_validate_pos_int_local(d, f"{name}[{i}]") for i, d in enumerate(shape)]
    return tuple(dims)


def _score_summary_local(scores: np.ndarray) -> Dict[str, float]:
    p05, med, p95 = np.quantile(scores, (0.05, 0.50, 0.95))
    return {
        "min": float(np.min(scores)),
        "p05": float(p05),
        "med": float(med),
        "p50": float(med),
        "p95": float(p95),
        "max": float(np.max(scores)),
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
    }


def _validate_real_2d_local(arr_like: Any, name: str, expected_cols: int) -> np.ndarray:
    arr = np.asarray(arr_like)
    if arr.dtype == np.bool_ or np.iscomplexobj(arr) or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be real numeric, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != expected_cols:
        raise ValueError(f"{name} must have shape (N>=1, {expected_cols}), got {arr.shape}")
    out = arr if np.issubdtype(arr.dtype, np.floating) else arr.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN/Inf)")
    return out


def audit_planar_zero_and_white_noise_fpr(
    model: TinyPlanarMLP,
    thresholds: Mapping[str, float],
    input_shape: Optional[Tuple[int, ...]] = None,
    noise_std: float = 0.0,
    n_samples: int = 200,
    seed: int = 42,
    preprocess_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    use_int8_sim: bool = False,
    fpr_warn_level: float = 0.10,
    prob_zero_warn: float = 0.50,
) -> Dict[str, Any]:
    """Audit a `TinyPlanarMLP` for zero-input and white-noise false-positive bias.

    Matches the return schema of `src.circ_cnn_shared.audit_zero_and_white_noise_fpr`.
    Zero-input probe evaluates an exact raw `(1, model.d_in)` zero vector (bypassing
    `preprocess_fn`). White-noise probe draws `rng.normal(0, noise_std, (n_samples, *input_shape))`,
    applies optional `preprocess_fn`, converts binary logits to sigmoid probabilities, and checks
    per-threshold FPR (`P(prob >= th)`).
    """
    if not isinstance(model, TinyPlanarMLP):
        raise TypeError(f"model must be a TinyPlanarMLP instance, got {type(model).__name__}")
    if not isinstance(thresholds, Mapping) or len(thresholds) == 0:
        raise ValueError("thresholds must be a non-empty mapping of {name: float in [0, 1]}")

    validated_thresholds: Dict[str, float] = {}
    for k, v in thresholds.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"threshold names must be non-empty strings, got {k!r}")
        validated_thresholds[k] = _validate_unit_float_local(v, f"thresholds[{k!r}]")

    if input_shape is None:
        shape_t: Tuple[int, ...] = (model.d_in,)
    else:
        shape_t = _validate_shape_tuple_local(input_shape, "input_shape")

    if isinstance(noise_std, (bool, np.bool_)) or not isinstance(noise_std, numbers.Real):
        raise ValueError(f"noise_std must be a finite real float >= 0, got {noise_std!r}")
    noise_std_f = float(noise_std)
    if not np.isfinite(noise_std_f) or noise_std_f < 0.0:
        raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")

    n_samples_i = _validate_pos_int_local(n_samples, "n_samples")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, numbers.Integral) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    seed_i = int(seed)

    if preprocess_fn is not None and not callable(preprocess_fn):
        raise ValueError(f"preprocess_fn must be callable or None, got {type(preprocess_fn).__name__}")
    if preprocess_fn is None and shape_t != (model.d_in,):
        raise ValueError(
            f"input_shape must be ({model.d_in},) when preprocess_fn is None, got {shape_t}"
        )

    if not isinstance(use_int8_sim, (bool, np.bool_)):
        raise ValueError(f"use_int8_sim must be a bool, got {use_int8_sim!r}")
    use_i8 = bool(use_int8_sim)

    fpr_warn_f = _validate_unit_float_local(fpr_warn_level, "fpr_warn_level")
    prob_zero_warn_f = _validate_unit_float_local(prob_zero_warn, "prob_zero_warn")

    if (
        isinstance(model.in_scale, (bool, np.bool_))
        or not isinstance(model.in_scale, numbers.Real)
        or not np.isfinite(float(model.in_scale))
        or float(model.in_scale) <= 0.0
    ):
        raise ValueError(f"model.in_scale must be finite and > 0, got {model.in_scale!r}")

    X_zero = np.zeros((1, model.d_in), dtype=np.float64)
    zero_logits = np.asarray(
        model.forward(X_zero, int8_sim=use_i8, return_probs=False)["bin"], dtype=np.float64
    )
    logit_zero = float(zero_logits[0])
    prob_zero = float(_sigmoid(zero_logits)[0])

    rng = np.random.default_rng(seed_i)
    X_raw_wn = rng.normal(0.0, noise_std_f, size=(n_samples_i, *shape_t))
    X_wn_in = preprocess_fn(X_raw_wn) if preprocess_fn is not None else X_raw_wn
    X_wn = _validate_real_2d_local(X_wn_in, "preprocessed white noise", model.d_in)
    if X_wn.shape[0] != n_samples_i:
        raise ValueError(
            f"preprocess_fn must preserve batch size {n_samples_i}, got {X_wn.shape[0]}"
        )

    wn_logits = np.asarray(
        model.forward(X_wn, int8_sim=use_i8, return_probs=False)["bin"], dtype=np.float64
    )
    wn_probs = _sigmoid(wn_logits)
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
        "white_noise_logit_summary": _score_summary_local(wn_logits),
        "white_noise_prob_summary": _score_summary_local(wn_probs),
        "white_noise_fpr": fpr_by_th,
        "fpr_warn_level": fpr_warn_f,
        "prob_zero_warn": prob_zero_warn_f,
        "flagged": flagged,
    }


def evaluate_planar_calibrated(
    model: TinyPlanarMLP,
    X_va: np.ndarray,
    y_bin_va: np.ndarray,
    va_shape_ids: Any,
    X_te: np.ndarray,
    y_bin_te: np.ndarray,
    *,
    te_shape_ids: Any = None,
    alpha: float = 0.05,
    threshold_key: str = "shape_max95_Mval",
    use_int8_sim: bool = True,
    return_raw_scores: bool = False,
) -> Dict[str, Any]:
    """Calibrate `TinyPlanarMLP` on validation nulls and evaluate test diagnostics on probs.

    Wires `src.circ_cnn_shared.fit_null_thresholds` and `evaluate_threshold_diagnostics`
    using sigmoid probabilities (`return_probs=True`) strictly fit on `y_bin_va == 0`.
    """
    if not isinstance(model, TinyPlanarMLP):
        raise TypeError(f"model must be a TinyPlanarMLP instance, got {type(model).__name__}")
    if not isinstance(use_int8_sim, (bool, np.bool_)):
        raise ValueError(f"use_int8_sim must be a bool, got {use_int8_sim!r}")
    use_i8 = bool(use_int8_sim)

    X_va_v = _validate_real_2d_local(X_va, "X_va", model.d_in)
    X_te_v = _validate_real_2d_local(X_te, "X_te", model.d_in)
    yv = np.asarray(y_bin_va)
    yt = np.asarray(y_bin_te)
    if yv.ndim != 1 or len(yv) != X_va_v.shape[0]:
        raise ValueError(f"y_bin_va length mismatch for X_va shape {X_va_v.shape}")
    if yt.ndim != 1 or len(yt) != X_te_v.shape[0]:
        raise ValueError(f"y_bin_te length mismatch for X_te shape {X_te_v.shape}")

    va_null = yv == 0
    if not np.any(va_null):
        raise ValueError("y_bin_va must contain at least one null sample (0) for calibration")
    te_pos = yt == 1
    te_neg = yt == 0
    if not np.any(te_pos) or not np.any(te_neg):
        raise ValueError("y_bin_te must contain both positive (1) and negative (0) samples")

    va_sids = np.asarray(va_shape_ids)
    if va_sids.ndim != 1 or len(va_sids) != len(yv):
        raise ValueError("va_shape_ids must be 1D with length matching y_bin_va")

    va_probs = model.forward(X_va_v, int8_sim=use_i8, return_probs=True)["bin"]
    te_probs = model.forward(X_te_v, int8_sim=use_i8, return_probs=True)["bin"]

    thresholds = fit_null_thresholds(va_probs[va_null], va_sids[va_null], alpha=alpha)
    if threshold_key not in thresholds:
        raise ValueError(f"Unknown threshold_key {threshold_key!r}; expected one of {sorted(thresholds)}")

    neg_sids = None
    if te_shape_ids is not None:
        ts = np.asarray(te_shape_ids)
        if ts.ndim != 1 or len(ts) != len(yt):
            raise ValueError("te_shape_ids must be 1D with length matching y_bin_te")
        neg_sids = ts[te_neg]

    diag = evaluate_threshold_diagnostics(
        te_probs[te_pos],
        te_probs[te_neg],
        float(thresholds[threshold_key]),
        neg_shape_ids=neg_sids,
        return_raw_scores=return_raw_scores,
    )
    return {
        "thresholds": thresholds,
        "threshold_key": threshold_key,
        "diagnostics": diag,
        "use_int8_sim": use_i8,
        "sim_eval_scope": SIMULATED_INT8_EVAL_TAG if use_i8 else "FP64_EVAL",
    }
