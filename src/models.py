"""Lightweight baseline model factories & pure-NumPy TinyML symmetric `int8` quantization.

Phase 3C placeholder interface (to be added on Colab T4 with PyTorch):
  - `Torch1DCNN` / `ResNet1D` / `ComplexCNN` with auto device selection (`cuda` if available else `cpu`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import LinearSVC


class NormThresholdDetector:
    """Simple scalar ||x||_2 threshold detector baseline."""

    def __init__(self, threshold: float = 0.0):
        self.threshold = float(threshold)

    def fit(self, X: np.ndarray, y: np.ndarray, spec_quantile: float = 0.95) -> "NormThresholdDetector":
        norms = np.linalg.norm(np.atleast_2d(X), axis=1)
        self.threshold = float(np.quantile(norms[y == 0], spec_quantile))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.linalg.norm(np.atleast_2d(X), axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= self.threshold).astype(int)


def make_model(name: str, seed: int = 42, **kwargs: Any):
    """Instantiate baseline scikit-learn models used across Stage 2B / Phase 3A."""
    if name == "NormThreshold":
        return NormThresholdDetector(**kwargs)
    if name == "LogReg":
        return LogisticRegression(
            C=float(kwargs.get("C", 1.0)),
            max_iter=int(kwargs.get("max_iter", 2000)),
            random_state=seed,
        )
    if name == "LinearSVC":
        return LinearSVC(
            C=float(kwargs.get("C", 1.0)),
            max_iter=int(kwargs.get("max_iter", 5000)),
            dual="auto",
            random_state=seed,
        )
    if name == "Ridge":
        return Ridge(alpha=float(kwargs.get("alpha", 10.0)))
    if name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=tuple(kwargs.get("hidden_layer_sizes", (32, 16))),
            activation="relu",
            alpha=float(kwargs.get("alpha", 1e-3)),
            batch_size=int(kwargs.get("batch_size", 64)),
            max_iter=int(kwargs.get("max_iter", 500)),
            early_stopping=bool(kwargs.get("early_stopping", True)),
            n_iter_no_change=int(kwargs.get("n_iter_no_change", 20)),
            random_state=seed,
        )
    if name == "MLPRegressor":
        return MLPRegressor(
            hidden_layer_sizes=tuple(kwargs.get("hidden_layer_sizes", (64, 32))),
            activation="relu",
            alpha=float(kwargs.get("alpha", 1e-3)),
            batch_size=int(kwargs.get("batch_size", 64)),
            max_iter=int(kwargs.get("max_iter", 400)),
            early_stopping=bool(kwargs.get("early_stopping", True)),
            random_state=seed,
        )
    raise ValueError(f"Unknown model name: {name!r}")


def fold_scaler_into_layer0(
    W: np.ndarray, b: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold fitted StandardScaler `(x - mean) / scale` directly into first linear layer."""
    inv_s = 1.0 / scale
    W_eff = W * inv_s[:, None]
    b_eff = b - (mean * inv_s) @ W
    return W_eff.astype(np.float32), b_eff.astype(np.float32)


def _quant_sym_int8_per_col(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(W), axis=0)
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
    Wq = np.clip(np.round(W / scales[None, :]), -127, 127).astype(np.int8)
    return Wq, scales


def _quant_sym_int8_tensor(x: np.ndarray) -> Tuple[np.ndarray, np.float32]:
    mx = float(np.max(np.abs(x)))
    s = mx / 127.0 if mx > 0 else 1.0
    xq = np.clip(np.round(x / s), -127, 127).astype(np.int8)
    return xq, np.float32(s)


def compute_footprint(layer_shapes: Sequence[Sequence[int]]) -> Dict[str, int]:
    """Compute exact parameter count, MACs, fp32 bytes, and symmetric int8 Flash bytes."""
    n_w = sum(int(s[0]) * int(s[1]) for s in layer_shapes)
    n_b = sum(int(s[1]) for s in layer_shapes)
    n_scales = n_b
    return {
        "n_params": int(n_w + n_b),
        "n_weights": int(n_w),
        "n_biases": int(n_b),
        "macs": int(n_w),
        "flash_fp32_bytes": int((n_w + n_b) * 4),
        "flash_int8_bytes": int(n_w * 1 + n_b * 4 + n_scales * 4),
        "scale_overhead_bytes": int(n_scales * 4),
    }


def quantize_mlp_int8(
    clf: Any,
    scaler: Any | None = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Quantize a fitted sklearn `LogisticRegression` or `MLPClassifier` to symmetric per-channel int8."""
    if hasattr(clf, "coefs_"):
        ws = [W.copy() for W in clf.coefs_]
        bs = [b.copy() for b in clf.intercepts_]
    elif hasattr(clf, "coef_"):
        ws = [clf.coef_.T.copy()]
        bs = [clf.intercept_.copy()]
    else:
        raise TypeError(f"Unsupported classifier type for int8 quantization: {type(clf)}")

    if scaler is not None:
        ws[0], bs[0] = fold_scaler_into_layer0(ws[0], bs[0], scaler.mean_, scaler.scale_)

    ws = [np.asarray(W, dtype=np.float32) for W in ws]
    bs = [np.asarray(b, dtype=np.float32) for b in bs]
    layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for W, b in zip(ws, bs):
        Wq, sW = _quant_sym_int8_per_col(W)
        layers.append((Wq, sW, b))

    meta = compute_footprint([W.shape for W in ws])
    meta["layer_shapes"] = [list(W.shape) for W in ws]
    return layers, meta


def forward_int8(
    X: np.ndarray,
    layers: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Pure-NumPy symmetric `int8` weight x dynamic `int8` activation forward pass (`int32` acc)."""
    X_arr = np.atleast_2d(np.asarray(X, dtype=np.float32))
    out = np.empty((X_arr.shape[0], layers[-1][0].shape[1]), dtype=np.float32)
    for n in range(X_arr.shape[0]):
        a = X_arr[n]
        for i, (Wq, sW, b) in enumerate(layers):
            aq, sA = _quant_sym_int8_tensor(a)
            acc = aq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            a = np.maximum(y, 0.0) if i < len(layers) - 1 else y
        out[n] = a
    return out


def save_int8_bundle(
    path: str | Path,
    layers: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Save quantized `(W_int8, sW_fp32, b_fp32)` layers into compressed `.npz`."""
    save_dict: Dict[str, np.ndarray] = {}
    for li, (Wq, sW, b) in enumerate(layers):
        save_dict[f"W{li}_int8"] = Wq
        save_dict[f"sW{li}_fp32"] = sW
        save_dict[f"b{li}_fp32"] = b
    np.savez_compressed(path, **save_dict)


def load_int8_bundle(path: str | Path) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load quantized `.npz` bundle matching Stage 2B `models/*_int8.npz` format."""
    d = np.load(path)
    layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    li = 0
    while f"W{li}_int8" in d:
        layers.append((d[f"W{li}_int8"], d[f"sW{li}_fp32"], d[f"b{li}_fp32"]))
        li += 1
    if not layers:
        raise ValueError(f"No quantized layers found in {path}")
    return layers
