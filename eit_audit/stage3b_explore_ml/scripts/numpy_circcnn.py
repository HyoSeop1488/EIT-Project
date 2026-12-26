"""Pure-NumPy tiny Circular-1D-CNN with exact analytic backprop, Adam, and int8 simulation.

Input convention: (B, L=16, C_in) in canonical excitation-relative order so circular
shifts along L correspond to physical 22.5-degree belt rotations.

Two head modes:
- task='binary':   Conv1(circ, k=3) -> ReLU -> Conv2(circ, k=3) -> ReLU
                   -> Global Mean+Max Pool (2*H2) -> Linear(2*H2, Hh) -> ReLU -> Linear(Hh, 1)
                   (strictly invariant to any cyclic shift along L=16!)
- task='sector8':  Conv1(circ, k=3) -> ReLU -> Conv2(circ, k=3) -> ReLU
                   -> Sector-aligned pair concat (B, 8, 2*H2) -> shared per-sector MLP
                   Linear(2*H2, Hh) -> ReLU -> Linear(Hh, 1) -> 8 logits
                   (strictly equivariant to 45-degree shifts along L=16!)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def _circ_pad_1d(X: np.ndarray, pad: int) -> np.ndarray:
    """Circular pad axis=1 of (B, L, C)."""
    if pad == 0:
        return X
    return np.concatenate([X[:, -pad:, :], X, X[:, :pad, :]], axis=1)


def _conv1d_circ_fwd(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """X: (B, L, C_in), W: (k, C_in, C_out), b: (C_out,) -> out: (B, L, C_out)."""
    k = W.shape[0]
    pad = k // 2
    Xp = _circ_pad_1d(X, pad)  # (B, L+2*pad, C_in)
    L = X.shape[1]
    # Build strided/stacked window (B, L, k*C_in) cleanly without mutating views
    cols = np.concatenate([Xp[:, i : i + L, :] for i in range(k)], axis=2)  # (B, L, k*C_in)
    W2 = W.reshape(k * W.shape[1], W.shape[2])
    out = cols @ W2 + b
    return out, cols


def _conv1d_circ_bwd(
    dOut: np.ndarray, cols: np.ndarray, W: np.ndarray, L: int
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
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softmax(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(zm)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_circcnn_footprint(
    C_in: int, H1: int, H2: int, Hh: int, k: int = 3, L: int = 16
) -> Dict[str, int]:
    """Exact params, MACs/frame, fp32 bytes, and ESTIMATED symmetric int8 Flash bytes."""
    p_c1 = k * C_in * H1 + H1
    p_c2 = k * H1 * H2 + H2
    p_h1 = (2 * H2) * Hh + Hh
    p_h2 = Hh * 1 + 1

    m_c1 = L * k * C_in * H1
    m_c2 = L * k * H1 * H2
    # binary head runs once; sector8 head runs 8 times (use max/exact separately!)
    m_h_bin = (2 * H2) * Hh + Hh
    m_h_s8 = 8 * ((2 * H2) * Hh + Hh)

    n_w_c = k * C_in * H1 + k * H1 * H2
    n_w_h = (2 * H2) * Hh + Hh
    n_b = H1 + H2 + Hh + 1
    # Per-output-channel int8 scales (fp32) + bias (fp32) + global input scale (4 B)
    n_scales = n_b
    est_int8 = (n_w_c + n_w_h) * 1 + n_b * 4 + n_scales * 4 + 4
    n_params = p_c1 + p_c2 + p_h1 + p_h2
    return {
        "n_params": int(n_params),
        "n_weights": int(n_w_c + n_w_h),
        "n_biases": int(n_b),
        "macs_binary": int(m_c1 + m_c2 + m_h_bin),
        "macs_sector8": int(m_c1 + m_c2 + m_h_s8),
        "flash_fp32_bytes": int(n_params * 4 + 4),
        "est_int8_bytes": int(est_int8),
    }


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


class TinyCircular1DCNN:
    """Tiny pure-NumPy Circular-1D-CNN for 16-electrode EIT rings."""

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
        assert task in ("binary", "sector8")
        self.C_in = C_in
        self.task = task
        self.H1 = H1
        self.H2 = H2
        self.Hh = Hh
        self.k = k
        self.input_scale = 1.0
        # Maps 8 sectors s=0..7 -> two ring indices (i_a, i_b) aligned with sector s.
        # Default sequential pairing; caller passes exact mesh-aligned pairing!
        if sector_pair_indices is None:
            self.sector_pairs = np.arange(16, dtype=np.int32).reshape(8, 2)
        else:
            self.sector_pairs = np.asarray(sector_pair_indices, dtype=np.int32)
            assert self.sector_pairs.shape == (8, 2)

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

    def footprint(self) -> Dict[str, int]:
        return compute_circcnn_footprint(self.C_in, self.H1, self.H2, self.Hh, self.k, 16)

    def forward_cache(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Forward pass on scaled input X (B, 16, C_in). Returns logits and cache."""
        B = X.shape[0]
        z1, cols1 = _conv1d_circ_fwd(X, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _conv1d_circ_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)  # (B, 16, H2)

        if self.task == "binary":
            p_mean = a2.mean(axis=1)  # (B, H2)
            idx_max = np.argmax(a2, axis=1)  # (B, H2)
            p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
            feat = np.concatenate([p_mean, p_max], axis=1)  # (B, 2*H2)
            zh = feat @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            logits = (ah @ self.params["Wh2"] + self.params["bh2"])[:, 0]  # (B,)
            cache = {
                "X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2,
                "idx_max": idx_max, "feat": feat, "zh": zh, "ah": ah,
            }
        else:
            # Equivariant sector-aligned pair concat -> (B, 8, 2*H2)
            p0 = a2[:, self.sector_pairs[:, 0], :]  # (B, 8, H2)
            p1 = a2[:, self.sector_pairs[:, 1], :]  # (B, 8, H2)
            feat = np.concatenate([p0, p1], axis=2)  # (B, 8, 2*H2)
            f2 = feat.reshape(B * 8, 2 * self.H2)
            zh = f2 @ self.params["Wh1"] + self.params["bh1"]
            ah = np.maximum(zh, 0.0)
            logits = (ah @ self.params["Wh2"] + self.params["bh2"]).reshape(B, 8)
            cache = {
                "X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2,
                "feat": f2, "zh": zh, "ah": ah,
            }
        return logits, cache

    def loss_and_grads(
        self, X: np.ndarray, y: np.ndarray, weight_decay: float = 1e-4, pos_weight: float = 1.0
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        B = X.shape[0]
        logits, c = self.forward_cache(X)

        if self.task == "binary":
            yt = y.astype(np.float64)
            p = _sigmoid(logits)
            # weighted BCE
            w = np.where(yt > 0.5, pos_weight, 1.0)
            loss_vec = w * (np.logaddexp(0.0, logits) - yt * logits)
            loss = float(np.mean(loss_vec))
            dlogits = (w * (p - yt) / B)[:, None]  # (B, 1)
            dah = dlogits @ self.params["Wh2"].T
            dWh2 = c["ah"].T @ dlogits
            dbh2 = dlogits.sum(axis=0)
            dzh = dah * (c["zh"] > 0.0)
            dWh1 = c["feat"].T @ dzh
            dbh1 = dzh.sum(axis=0)
            dfeat = dzh @ self.params["Wh1"].T
            dmean = dfeat[:, : self.H2]
            dmax = dfeat[:, self.H2 :]
            da2 = np.broadcast_to((dmean / 16.0)[:, None, :], (B, 16, self.H2)).copy()
            b_idx = np.arange(B)[:, None]
            c_idx = np.arange(self.H2)[None, :]
            np.add.at(da2, (b_idx, c["idx_max"], c_idx), dmax)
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
        if self.task == "binary":
            return _sigmoid(logits)
        return _softmax(logits)

    def quantize_int8(self) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Symmetric per-output-channel int8 weight quantization (simulated int32 acc)."""
        q: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for wk, bk in [("W1", "b1"), ("W2", "b2"), ("Wh1", "bh1"), ("Wh2", "bh2")]:
            Wq, sW = _quant_sym_int8_last(self.params[wk])
            q[wk] = (Wq, sW, self.params[bk].astype(np.float32))
        return q

    def predict_proba_int8_sim(self, X_raw: np.ndarray, qparams: dict) -> np.ndarray:
        """Simulated symmetric int8 weight x dynamic int8 activation forward pass (int32 acc)."""
        Xs = (X_raw * self.input_scale).astype(np.float32)
        B = Xs.shape[0]
        logits_all = np.empty((B,) if self.task == "binary" else (B, 8), dtype=np.float32)

        def conv_q(x_f: np.ndarray, qentry) -> np.ndarray:
            Wq, sW, b = qentry
            k, cin, cout = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)  # (16, k*cin)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * cin, cout).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def lin_q(x_f: np.ndarray, qentry, relu: bool) -> np.ndarray:
            Wq, sW, b = qentry
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        for n in range(B):
            a1 = conv_q(Xs[n], qparams["W1"])
            a2 = conv_q(a1, qparams["W2"])
            if self.task == "binary":
                feat = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
                ah = lin_q(feat, qparams["Wh1"], relu=True)
                logits_all[n] = lin_q(ah, qparams["Wh2"], relu=False)[0, 0]
            else:
                feat = np.concatenate([a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1)
                ah = lin_q(feat, qparams["Wh1"], relu=True)
                logits_all[n] = lin_q(ah, qparams["Wh2"], relu=False)[:, 0]

        if self.task == "binary":
            return _sigmoid(logits_all.astype(np.float64))
        return _softmax(logits_all.astype(np.float64))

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
    ) -> List[Dict[str, float]]:
        """Train with Adam + cosine LR + best-val checkpointing."""
        from sklearn.metrics import roc_auc_score

        rng = np.random.default_rng(seed)
        # Global scalar standardization preserves exact shift equivariance!
        self.input_scale = float(1.0 / max(np.std(X_tr_raw), 1e-8))
        Xtr = (X_tr_raw * self.input_scale).astype(np.float64)
        Xva = (X_va_raw * self.input_scale).astype(np.float64)

        pos_w = 1.0
        if self.task == "binary":
            n_pos = max(int(np.sum(y_tr == 1)), 1)
            n_neg = max(int(np.sum(y_tr == 0)), 1)
            pos_w = float(n_neg / n_pos)

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_score = -1.0
        best_params = {k: val.copy() for k, val in self.params.items()}
        history: List[Dict[str, float]] = []
        N = Xtr.shape[0]

        for ep in range(1, epochs + 1):
            # Cosine LR decay
            lr_t = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            ep_loss = 0.0
            n_b = 0
            dead_sum = 0.0
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                Xb = Xtr[bi].copy()
                yb = y_tr[bi].copy()

                # Online symmetry augmentation:
                if aug_flip_fn is not None and aug_flip_prob > 0:
                    Xb, yb = aug_flip_fn(Xb, yb, rng, aug_flip_prob)
                if aug_shift_prob > 0:
                    for i in range(Xb.shape[0]):
                        if rng.random() < aug_shift_prob:
                            if self.task == "binary":
                                sh = int(rng.integers(0, 16))
                                Xb[i] = np.roll(Xb[i], shift=sh, axis=0)
                            else:
                                # Exact 45-degree shift preserves sector pairs cleanly (shift=2*s)
                                s_sh = int(rng.integers(0, 8))
                                # For our sector_pairs, check row direction (e goes CW: -22.5 deg/step)
                                Xb[i] = np.roll(Xb[i], shift=-2 * s_sh, axis=0)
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


def verify_gradients() -> float:
    """Finite-difference gradient check for both binary and sector8 heads."""
    rng = np.random.default_rng(123)
    max_rel = 0.0
    eps = 1e-6
    for task in ("binary", "sector8"):
        net = TinyCircular1DCNN(C_in=12, task=task, H1=4, H2=4, Hh=4, k=3, seed=7)
        for bk in ("b1", "b2", "bh1", "bh2"):
            net.params[bk] = rng.normal(0.0, 0.25, size=net.params[bk].shape)
        X = rng.normal(0.0, 1.0, size=(3, 16, 12))
        y = np.array([0, 1, 1]) if task == "binary" else np.array([0, 3, 7])
        _, grads, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=1.3 if task == "binary" else 1.0)
        for k in net.params:
            it = np.nditer(net.params[k], flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(net.params[k][idx])
                net.params[k][idx] = orig + eps
                lp, _, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=1.3 if task == "binary" else 1.0)
                net.params[k][idx] = orig - eps
                lm, _, _ = net.loss_and_grads(X, y, weight_decay=1e-3, pos_weight=1.3 if task == "binary" else 1.0)
                net.params[k][idx] = orig
                num = (lp - lm) / (2.0 * eps)
                ana = float(grads[k][idx])
                rel = abs(ana - num) / max(abs(ana), abs(num), 1e-4)
                max_rel = max(max_rel, rel)
                it.iternext()
    assert max_rel < 1e-5, f"Gradient check failed: max_rel={max_rel:.3e}"
    return max_rel


if __name__ == "__main__":
    rel = verify_gradients()
    print(f"Gradient check PASSED: max_rel_err = {rel:.3e}")
    for C in (12, 13):
        fp = compute_circcnn_footprint(C_in=C, H1=12, H2=12, Hh=12, k=3, L=16)
        print(f"C_in={C} H=(12,12,12): {fp}")
