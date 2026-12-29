"""Opsi C shared helpers: CircCNN_shared (multi-head shared trunk), baseline proxies & metrics.

PHYSICAL SCOPE:
  - 2D_4LAYER_CEM_HZ_1M (NOT 3D)
  - SYNTHETIC_MULTI_ANATOMY_PROXIES
  - ESTIMATED_INT8_BYTES, SIMULATED_INT8_EVAL, DESKTOP_CPU_TIMING_ONLY

Read-only reuse of `src/` and `eit_audit/stage3d_multi_anatomy_bias_audit/scripts/anatomy_common.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OPSI_B_SCRIPTS = ROOT / "eit_audit" / "stage3d_multi_anatomy_bias_audit" / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(OPSI_B_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(OPSI_B_SCRIPTS))

from anatomy_common import (
    EquivCircCNN,
    HeadSpec,
    TinyMLP,
    _circ_conv_bwd,
    _circ_conv_fwd,
    _sigmoid,
    _softmax,
    brain_radius_m,
    build_parametric_head_mesh,
    head_bg_admittivities,
    load_dielectric_config,
    make_ring_tensor,
    outer_radius,
)
from src.cem_2d import ComplexCEMForward, add_complex_inclusion, angle_to_sector8, extract_voltages
from src.protocols import build_protocol_pairs
from src.robust_pperp import ProjectorSpec, mat_to_real, rank1_detrend, to_real, tune_soft_lambda
from src.tinygn import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    _quant_sym_int8_last,
    _quant_sym_int8_tensor,
    build_polar_grid_projector_from_mesh,
    build_weighted_tikh_svd,
    centroid_from_ds,
    compress_projector_svd,
    eval_svd_int8_sim,
    gcv_and_lcurve,
    projector_from_svd,
)

# ---------------------------------------------------------------------------
# Shared-trunk Circular 1D CNN (ONE Conv1d trunk -> bin, s8, 2cls, xy heads)
# ---------------------------------------------------------------------------


class SharedEquivCircCNN:
    """Pure-NumPy shared-trunk circular 1D CNN with exact shift equivariance.

    Architecture (L=16 ring, C_in=24):
      Trunk:
        - CircConv1d(C_in -> H1, k=3) + ReLU
        - CircConv1d(H1   -> H2, k=3) + ReLU   -> a2 (B, 16, H2)
      Heads (ALL sharing a2):
        - `binary`: [mean(a2), max(a2)] (2*H2) -> Linear(Hh)+ReLU -> Linear(1)
        - `2class`: [mean(a2), max(a2)] (2*H2) -> Linear(Hh)+ReLU -> Linear(1)
        - `sector8`: pair [a2[:,2s], a2[:,2s+1]] (2*H2) x 8 -> Linear(Hh)+ReLU -> Linear(1)
        - `xy` (optional): per-el a2[:,l] (H2) x 16 -> Linear(Hh)+ReLU -> Linear(2) (attn * rad * unit_vec)

    Exact equivariance:
      - `binary` & `2class`: 1-electrode (22.5 deg) shift invariant.
      - `sector8`: 2-electrode (45 deg CCW) shift equivariant (rolls sector logits by +1).
      - `xy`: 1-electrode (22.5 deg CCW) shift equivariant (rotates output by R(+22.5 deg)).
    """

    def __init__(
        self,
        C_in: int = 24,
        H1: int = 8,
        H2: int = 8,
        Hh: int = 8,
        k: int = 3,
        include_xy: bool = True,
        seed: int = 42,
    ) -> None:
        self.C_in = int(C_in)
        self.H1 = int(H1)
        self.H2 = int(H2)
        self.Hh = int(Hh)
        self.k = int(k)
        self.include_xy = bool(include_xy)
        self.input_scale = 1.0
        self.sector_pairs = np.arange(16, dtype=np.int32).reshape(8, 2)
        angles = np.arange(16, dtype=np.float64) * (2.0 * np.pi / 16.0)
        self.unit_vecs = np.stack([np.cos(angles), np.sin(angles)], axis=1)

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (k * C_in)), size=(k, C_in, H1)),
            "b1": np.zeros(H1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (k * H1)), size=(k, H1, H2)),
            "b2": np.zeros(H2, dtype=np.float64),
            # Binary head
            "Wb1": rng.normal(0.0, np.sqrt(2.0 / (2 * H2)), size=(2 * H2, Hh)),
            "bb1": np.zeros(Hh, dtype=np.float64),
            "Wb2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, 1)),
            "bb2": np.zeros(1, dtype=np.float64),
            # 2-class head
            "Wc1": rng.normal(0.0, np.sqrt(2.0 / (2 * H2)), size=(2 * H2, Hh)),
            "bc1": np.zeros(Hh, dtype=np.float64),
            "Wc2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, 1)),
            "bc2": np.zeros(1, dtype=np.float64),
            # Sector8 head
            "Ws1": rng.normal(0.0, np.sqrt(2.0 / (2 * H2)), size=(2 * H2, Hh)),
            "bs1": np.zeros(Hh, dtype=np.float64),
            "Ws2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, 1)),
            "bs2": np.zeros(1, dtype=np.float64),
        }
        if self.include_xy:
            self.params.update({
                "Wx1": rng.normal(0.0, np.sqrt(2.0 / H2), size=(H2, Hh)),
                "bx1": np.zeros(Hh, dtype=np.float64),
                "Wx2": rng.normal(0.0, np.sqrt(1.0 / Hh), size=(Hh, 2)),
                "bx2": np.zeros(2, dtype=np.float64),
            })

    def footprint(self) -> dict:
        """Exact params, ESTIMATED_INT8_BYTES, and MACs/frame (trunk + per-head + worst-case totals)."""
        L = 16
        w_trunk = self.params["W1"].size + self.params["W2"].size
        b_trunk = self.params["b1"].size + self.params["b2"].size
        mac_trunk = L * w_trunk

        def _h(prefix: str, mult: int):
            nw = self.params[f"{prefix}1"].size + self.params[f"{prefix}2"].size
            nb = self.params[f"{prefix}1"].size // self.params[f"{prefix}1"].shape[0] + self.params[f"{prefix}2"].shape[1]
            # Exact bias count from actual arrays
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
        }

    def forward_cache(self, X: np.ndarray) -> Tuple[dict, dict]:
        B = X.shape[0]
        z1, cols1 = _circ_conv_fwd(X, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _circ_conv_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)

        p_mean = a2.mean(axis=1)
        idx_max = np.argmax(a2, axis=1)
        p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
        feat_pool = np.concatenate([p_mean, p_max], axis=1)

        # Binary head
        zh_b = feat_pool @ self.params["Wb1"] + self.params["bb1"]
        ah_b = np.maximum(zh_b, 0.0)
        out_b = (ah_b @ self.params["Wb2"] + self.params["bb2"])[:, 0]

        # 2-class head
        zh_c = feat_pool @ self.params["Wc1"] + self.params["bc1"]
        ah_c = np.maximum(zh_c, 0.0)
        out_c = (ah_c @ self.params["Wc2"] + self.params["bc2"])[:, 0]

        # Sector8 head
        p0 = a2[:, self.sector_pairs[:, 0], :]
        p1 = a2[:, self.sector_pairs[:, 1], :]
        feat_s = np.concatenate([p0, p1], axis=2).reshape(B * 8, 2 * self.H2)
        zh_s = feat_s @ self.params["Ws1"] + self.params["bs1"]
        ah_s = np.maximum(zh_s, 0.0)
        out_s = (ah_s @ self.params["Ws2"] + self.params["bs2"]).reshape(B, 8)

        outs = {"bin": out_b, "2cls": out_c, "s8": out_s}
        cache = {
            "X": X, "cols1": cols1, "z1": z1, "cols2": cols2, "z2": z2, "a2": a2,
            "idx_max": idx_max, "feat_pool": feat_pool,
            "zh_b": zh_b, "ah_b": ah_b,
            "zh_c": zh_c, "ah_c": ah_c,
            "feat_s": feat_s, "zh_s": zh_s, "ah_s": ah_s,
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
        w_bin: float = 1.0,
        w_2cls: float = 0.6,
        w_s8: float = 0.7,
        w_xy: float = 0.8,
        pos_weight_bin: float = 1.0,
        pos_weight_2cls: float = 1.0,
        weight_decay: float = 5e-4,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, float]]:
        B = X.shape[0]
        outs, c = self.forward_cache(X)
        yb = y_bin.astype(np.float64)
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
            yc = y_2cls.astype(np.float64)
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
                grads["Wc1"] = c["feat_pool"].T @ dzh_c
                grads["bc1"] = dzh_c.sum(axis=0)
                dfeat_p = dfeat_p + (dzh_c @ self.params["Wc1"].T)

        # Backprop pooled mean/max feature into a2
        da2 += (dfeat_p[:, : self.H2] / 16.0)[:, None, :]
        np.add.at(da2, (np.arange(B)[:, None], c["idx_max"], np.arange(self.H2)[None, :]), dfeat_p[:, self.H2 :])

        # 3. Sector8 head (anomalies only)
        if n_a > 0 and w_s8 > 0.0:
            probs_s = _softmax(outs["s8"][ma], axis=1)
            yi_s = y_s8[ma].astype(int)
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
            np.add.at(da2, (slice(None), self.sector_pairs[:, 0], slice(None)), dfeat_s[:, :, : self.H2])
            np.add.at(da2, (slice(None), self.sector_pairs[:, 1], slice(None)), dfeat_s[:, :, self.H2 :])

        # 4. Equivariant xy head (anomalies only)
        if self.include_xy and y_xy is not None and n_a > 0 and w_xy > 0.0:
            diff_a = outs["xy"][ma] - y_xy[ma]
            lx = float(0.5 * np.mean(np.sum(diff_a ** 2, axis=1)))
            losses["xy"] = lx
            dout_x = np.zeros((B, 2), dtype=np.float64)
            dout_x[ma] = w_xy * diff_a / n_a
            dwr = dout_x @ self.unit_vecs.T
            att, rad = c["att"], c["rad"]
            datt = dwr * rad
            drad = dwr * att
            dot = np.sum(datt * att, axis=1, keepdims=True)
            draw = np.stack([att * (datt - dot), drad * rad * (1.0 - rad)], axis=2).reshape(B * 16, 2)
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

        total = w_bin * losses["bin"] + w_2cls * losses["2cls"] + w_s8 * losses["s8"] + w_xy * losses["xy"]
        if weight_decay > 0.0:
            for k in self.params:
                if k.startswith("W"):
                    total += 0.5 * weight_decay * float(np.sum(self.params[k] ** 2))
                    grads[k] = grads[k] + weight_decay * self.params[k]
        losses["total"] = float(total)
        return float(total), grads, losses

    def predict(self, X_raw: np.ndarray) -> dict:
        outs, _ = self.forward_cache(X_raw * self.input_scale)
        res = {
            "bin": _sigmoid(outs["bin"]),
            "2cls": _sigmoid(outs["2cls"]),
            "s8": _softmax(outs["s8"], axis=1),
        }
        if self.include_xy:
            res["xy"] = outs["xy"]
        return res

    def quantize_int8(self) -> dict:
        pairs = [("W1", "b1"), ("W2", "b2"), ("Wb1", "bb1"), ("Wb2", "bb2"),
                 ("Wc1", "bc1"), ("Wc2", "bc2"), ("Ws1", "bs1"), ("Ws2", "bs2")]
        if self.include_xy:
            pairs.extend([("Wx1", "bx1"), ("Wx2", "bx2")])
        q = {}
        for wk, bk in pairs:
            Wq, sW = _quant_sym_int8_last(self.params[wk].astype(np.float32))
            q[wk] = (Wq, sW, self.params[bk].astype(np.float32))
        return q

    def predict_int8_sim(self, X_raw: np.ndarray, qparams: dict) -> dict:
        Xs = (X_raw * self.input_scale).astype(np.float32)
        B = Xs.shape[0]
        ob = np.empty((B,), dtype=np.float32)
        oc = np.empty((B,), dtype=np.float32)
        os8 = np.empty((B, 8), dtype=np.float32)
        oxy = np.empty((B, 2), dtype=np.float32) if self.include_xy else None

        def _conv_q(x_f, qe):
            Wq, sW, b = qe
            k, cin, cout = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * cin, cout).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def _lin_q(x_f, qe, relu):
            Wq, sW, b = qe
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        for n in range(B):
            a1 = _conv_q(Xs[n], qparams["W1"])
            a2 = _conv_q(a1, qparams["W2"])
            fp = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
            ob[n] = _lin_q(_lin_q(fp, qparams["Wb1"], True), qparams["Wb2"], False)[0, 0]
            oc[n] = _lin_q(_lin_q(fp, qparams["Wc1"], True), qparams["Wc2"], False)[0, 0]
            fs = np.concatenate([a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1)
            os8[n] = _lin_q(_lin_q(fs, qparams["Ws1"], True), qparams["Ws2"], False)[:, 0]
            if self.include_xy and oxy is not None:
                raw = _lin_q(_lin_q(a2, qparams["Wx1"], True), qparams["Wx2"], False)
                att = _softmax(raw[:, 0].astype(np.float64))[None, :]
                rad = _sigmoid(raw[:, 1].astype(np.float64))[None, :]
                oxy[n] = ((att * rad) @ self.unit_vecs).astype(np.float32)[0]

        res = {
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
    ) -> List[dict]:
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score

        rng = np.random.default_rng(seed)
        self.input_scale = float(1.0 / max(np.std(X_tr_raw), 1e-12))
        Xtr = X_tr_raw * self.input_scale
        Xva = X_va_raw * self.input_scale

        pos_wb = float(max(np.sum(y_bin_tr == 0), 1) / max(np.sum(y_bin_tr == 1), 1))
        mc_tr = (y_bin_tr == 1) & (y_2cls_tr >= 0)
        pos_wc = float(max(np.sum(y_2cls_tr[mc_tr] == 0), 1) / max(np.sum(y_2cls_tr[mc_tr] == 1), 1))

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_val_loss = float("inf")
        best_params = {k: val.copy() for k, val in self.params.items()}
        history = []
        N = Xtr.shape[0]
        ma_va = y_bin_va == 1
        for ep in range(1, epochs + 1):
            lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            ep_losses = {"total": 0.0, "bin": 0.0, "2cls": 0.0, "s8": 0.0, "xy": 0.0}
            n_b = 0
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                yxy_b = y_xy_tr[bi] if (self.include_xy and y_xy_tr is not None) else None
                loss, grads, ldict = self.loss_and_grads(
                    Xtr[bi], y_bin_tr[bi], y_2cls_tr[bi], y_s8_tr[bi], yxy_b,
                    w_bin=w_bin, w_2cls=w_2cls, w_s8=w_s8, w_xy=w_xy,
                    pos_weight_bin=pos_wb, pos_weight_2cls=pos_wc, weight_decay=weight_decay,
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

            # Eval val loss & metrics
            vl, _, vld = self.loss_and_grads(
                Xva, y_bin_va, y_2cls_va, y_s8_va, y_xy_va if self.include_xy else None,
                w_bin=w_bin, w_2cls=w_2cls, w_s8=w_s8, w_xy=w_xy,
                pos_weight_bin=1.0, pos_weight_2cls=1.0, weight_decay=0.0,
            )
            vp, _ = self.forward_cache(Xva)
            p_b = _sigmoid(vp["bin"])
            p_c = _sigmoid(vp["2cls"][ma_va])
            p_s = _softmax(vp["s8"][ma_va], axis=1)
            val_auroc = float(roc_auc_score(y_bin_va, p_b)) if len(np.unique(y_bin_va)) == 2 else 0.5
            val_s8 = float(np.mean(np.argmax(p_s, axis=1) == y_s8_va[ma_va]))
            val_bal2 = float(balanced_accuracy_score(y_2cls_va[ma_va], (p_c >= 0.5).astype(int)))
            val_pe = float(np.median(np.linalg.norm(vp["xy"][ma_va] - y_xy_va[ma_va], axis=1))) if (self.include_xy and y_xy_va is not None) else float("nan")
            if vl < best_val_loss:
                best_val_loss = vl
                best_params = {k: val.copy() for k, val in self.params.items()}
            history.append({
                "epoch": ep,
                "train_loss": ep_losses["total"] / max(n_b, 1),
                "val_loss": vl,
                "val_auroc": val_auroc,
                "val_sec8": val_s8,
                "val_bal2": val_bal2,
                "val_pe_r": val_pe,
                "val_l_bin": vld["bin"],
                "val_l_s8": vld["s8"],
                "val_l_2cls": vld["2cls"],
                "val_l_xy": vld["xy"],
            })
        self.params = best_params
        return history


def verify_shared_circcnn(eps: float = 1e-6) -> dict:
    """Verify exact cyclic-shift equivariance and central FD gradients of SharedEquivCircCNN."""
    rng = np.random.default_rng(2026)
    net = SharedEquivCircCNN(C_in=24, H1=6, H2=6, Hh=6, k=3, include_xy=True, seed=11)
    for k in net.params:
        if k.startswith("b"):
            net.params[k] = rng.normal(0.0, 0.2, size=net.params[k].shape)

    # 1. Exact cyclic-shift equivariance across 1-el (+22.5 deg) and 2-el (+45 deg) shifts
    X0 = rng.normal(0.0, 1.0, size=(3, 16, 24))
    out0 = net.predict(X0)
    # 1-el shift: roll axis=1 by +1
    out1 = net.predict(np.roll(X0, shift=1, axis=1))
    eq_bin_1 = float(np.max(np.abs(out1["bin"] - out0["bin"])))
    eq_2cls_1 = float(np.max(np.abs(out1["2cls"] - out0["2cls"])))
    th = 2.0 * np.pi / 16.0
    R1 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    eq_xy_1 = float(np.max(np.abs(out1["xy"] - out0["xy"] @ R1.T)))
    # 2-el shift: sector8 rolls by +1
    out2 = net.predict(np.roll(X0, shift=2, axis=1))
    eq_s8_2 = float(np.max(np.abs(out2["s8"] - np.roll(out0["s8"], shift=1, axis=1))))

    # Check opp_unique_d8 exact antiparallel expansion shift equivariance
    X_opp = rng.normal(0.0, 1.0, size=(2, 8, 12))
    r16 = np.concatenate([X_opp, -np.roll(X_opp, shift=6, axis=-1)], axis=-2)
    eq_opp_anti = float(np.max(np.abs(np.roll(r16, shift=8, axis=1) - (-np.roll(r16, shift=6, axis=-1)))))

    # 2. Central FD gradient check on ALL parameters (multi-task joint loss)
    X = rng.normal(0.0, 1.0, size=(4, 16, 24))
    yb = np.array([0, 1, 1, 0])
    yc = np.array([-1, 0, 1, -1])
    ys = np.array([-1, 2, 7, -1])
    yxy = rng.uniform(-0.5, 0.5, size=(4, 2))
    _, grads, _ = net.loss_and_grads(X, yb, yc, ys, yxy, w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, pos_weight_bin=1.2, pos_weight_2cls=1.4, weight_decay=1e-3)
    max_grad_rel = 0.0
    per_param = {}
    for k in net.params:
        mx_k = 0.0
        it = np.nditer(net.params[k], flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(net.params[k][idx])
            net.params[k][idx] = orig + eps
            lp, _, _ = net.loss_and_grads(X, yb, yc, ys, yxy, w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, pos_weight_bin=1.2, pos_weight_2cls=1.4, weight_decay=1e-3)
            net.params[k][idx] = orig - eps
            lm, _, _ = net.loss_and_grads(X, yb, yc, ys, yxy, w_bin=1.0, w_2cls=0.6, w_s8=0.7, w_xy=0.8, pos_weight_bin=1.2, pos_weight_2cls=1.4, weight_decay=1e-3)
            net.params[k][idx] = orig
            num = (lp - lm) / (2.0 * eps)
            ana = float(grads[k][idx])
            rel = abs(ana - num) / max(abs(ana), abs(num), 1e-4)
            mx_k = max(mx_k, rel)
            it.iternext()
        per_param[k] = mx_k
        max_grad_rel = max(max_grad_rel, mx_k)

    return {
        "eq_bin_1el": eq_bin_1,
        "eq_2cls_1el": eq_2cls_1,
        "eq_s8_2el": eq_s8_2,
        "eq_xy_1el": eq_xy_1,
        "eq_opp8_antipar": eq_opp_anti,
        "max_fd_grad_rel": max_grad_rel,
        "per_param_fd_grad_rel": per_param,
    }


def extract_baseline_proxies(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Label-free per-subject baseline voltage proxies (computed from healthy ref V1, V2 only!).

    Features (6-d):
      [log(||V2||), log(||V1||), log(||V2||/||V1||), log(max|V2|/min|V2|),
       std(|V2|)/mean(|V2|), mean(angle(V2/V1))]
    """
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    a2 = np.abs(v2)
    ph = float(np.mean(np.angle(v2 / np.where(np.abs(v1) > 1e-30, v1, 1.0))))
    return np.array([
        np.log(max(n2, 1e-30)),
        np.log(max(n1, 1e-30)),
        np.log(max(n2 / max(n1, 1e-30), 1e-30)),
        np.log(max(float(np.max(a2)) / max(float(np.min(a2)), 1e-30), 1.0)),
        float(np.std(a2) / max(float(np.mean(a2)), 1e-30)),
        ph,
    ], dtype=np.float64)


def conformal_quantile(scores_null: np.ndarray, alpha: float = 0.05) -> float:
    """Finite-sample split-conformal quantile: ceil((n+1)*(1-alpha))-th order statistic."""
    s = np.sort(np.asarray(scores_null, dtype=np.float64))
    n = len(s)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k >= n:
        return float(s[-1])
    if k <= 1:
        return float(s[0])
    return float(s[k - 1])
