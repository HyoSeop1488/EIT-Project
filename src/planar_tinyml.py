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

from typing import Dict, Optional, Tuple

import numpy as np

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    _roc_auc_binary,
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

    def _split_out(self, z: np.ndarray) -> Dict[str, np.ndarray]:
        return {
            "bin": z[:, 0],
            "2cls": z[:, 1],
            "quad4": z[:, 2:6],
            "uvd": np.concatenate([np.tanh(z[:, 6:8]), _sigmoid(z[:, 8:9])], axis=1),
        }

    def forward(self, X: np.ndarray, *, int8_sim: bool = False) -> Dict[str, np.ndarray]:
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
        return self._split_out(z)

    def forward_int8_sim(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        return self.forward(X, int8_sim=True)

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
        seed: int = 42,
    ) -> Dict[str, float]:
        rng = np.random.default_rng(seed)
        X_tr = np.asarray(X_tr, dtype=np.float64)
        X_va = np.asarray(X_va, dtype=np.float64)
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

            # Evaluate validation AUROC
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                va_out = self.forward(X_va, int8_sim=False)
                auroc = float(_roc_auc_binary(y_bin_va, va_out["bin"]))
                if auroc >= best_score:
                    best_score = auroc
                    best_state = self.get_params()

        self.set_params(best_state)
        return {"best_val_auroc": float(best_score)}
