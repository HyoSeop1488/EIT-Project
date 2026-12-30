#!/usr/bin/env python3
"""Standalone Step 3 validation for ring_g2a 2-class (bal2) ablation candidates.

Compares strictly 3 configurations across all 10 `ring_g2a` Gate 0 datasets:
  - `C0_baseline`: Exact `main @ 774a54b` baseline (`ddv_fd_c`, `w_2cls=0.6`,
    `SharedEquivCircCNN(H=8)`, `1,684 B` est., `14,928` MACs).
  - `A4c_clip_w15`: Simplest justified pure-`fdEIT` in-scope fix
    (`w_i = min(1.0, 1.2 / |c_i|)` on `ddv_fd_c` before `P_perp` + `w_2cls=1.5`;
    `0` extra bytes, `0` extra MACs, preserves `cm_scale` and `a_i(t)` cancellation).
  - `B1_clip_rho`: Separate physics side-channel comparison using the exact same 4
    inference-time arrays `(V_10k, V_100k, V_ref_10k, V_ref_100k)`:
    `clip_fd` + `[Re(rho_perp), Im(rho_perp)]` (where
    `rho_perp = <w_i * V2_res, w_i * ddv_fd_c> / ||w_i * V2_res||^2` and
    `V2_res = align_alpha_complex(V_100k, V_ref_100k)`) appended ONLY to the `2cls`
    head (`w_2cls=0.6`). Explicitly tagged `DUAL_FD_PLUS_ALPHA_V2_RES`.

Does NOT modify `src/`, `configs/`, `*.npz`, or existing baseline summary JSONs.
All footprint/quantization/timing figures are strictly tagged
`ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, and `DESKTOP_CPU_TIMING_ONLY`.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    SharedEquivCircCNN,
    _circ_conv_bwd,
    _circ_conv_fwd,
    _roc_auc_binary,
    _sigmoid,
    _softmax,
    audit_zero_and_white_noise_fpr,
    evaluate_threshold_diagnostics,
    fit_null_thresholds,
    make_ring_tensor,
)
from src.dataset_schema import Gate0Dataset, load_gate0_dataset, split_disjoint_subjects
from src.features import align_alpha_complex, calibrate_ci_complex
from src.multimode_pipeline import (
    apply_pperp_real,
    compute_calibrated_fd_features,
    fit_train_null_pperp,
    reorder_std_to_rel_if_needed,
)
from src.protocols import build_channel_perm_from_pairs, build_protocol_pairs
from src.tinygn import _quant_sym_int8_last, _quant_sym_int8_tensor

PIPE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = PIPE_DIR / "data" / "gate0_dual"
OUT_JSON = PIPE_DIR / "demo_outputs" / "ring_2cls_ablation_summary.json"
BASELINE_JSON = PIPE_DIR / "demo_outputs" / "gate0_post_fix_summary.json"

RING_NAMES: Tuple[str, ...] = (
    "cranial_ring",
    "thorax_ring",
    "calf_ring",
    "thigh_ring",
    "forearm_ring",
)
PROTOCOLS: Tuple[Tuple[str, str], ...] = (
    ("", "opp_unique_d8"),
    ("_skip5", "skip5_d6"),
)
CANDIDATES: Tuple[str, ...] = ("C0_baseline", "A4c_clip_w15", "B1_clip_rho")
CV_SEEDS: Tuple[int, ...] = (42, 43, 44)
CLIP_ABS = 1.2
RHO_CLIP = 5.0
EPOCHS = 65
BATCH_SIZE = 32
LR = 4e-3
WD = 5e-4


def _bal2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    m0 = y_true == 0
    m1 = y_true == 1
    if not np.any(m0) or not np.any(m1):
        return 0.5
    return 0.5 * (float(np.mean(y_pred[m0] == 0)) + float(np.mean(y_pred[m1] == 1)))


def compute_clipped_fd(
    V1: np.ndarray,
    V2: np.ndarray,
    Vref1: np.ndarray,
    Vref2: np.ndarray,
    sids: np.ndarray,
    clip_abs: float = CLIP_ABS,
) -> np.ndarray:
    """Bounded `|c_i|`-clipped calibrated fdEIT `[Re; Im]` features `(N, 2M)`."""
    N, M = V1.shape
    out = np.zeros((N, 2 * M), dtype=np.float64)
    for i in range(N):
        sid = int(sids[i])
        r1, r2 = Vref1[sid], Vref2[sid]
        cal = calibrate_ci_complex(V1[i], V2[i], r1, r2)
        wi = np.minimum(1.0, clip_abs / np.maximum(np.abs(cal["c_i"]), 1e-30))
        norm2 = max(float(np.linalg.norm(r2)), 1e-30)
        z = wi * cal["ddv_fd_c"] / norm2
        out[i, :M] = z.real
        out[i, M:] = z.imag
    return out


def compute_rho_perp_2d(
    V1: np.ndarray,
    V2: np.ndarray,
    Vref1: np.ndarray,
    Vref2: np.ndarray,
    sids: np.ndarray,
    clip_abs: float = CLIP_ABS,
    rho_clip: float = RHO_CLIP,
) -> np.ndarray:
    """Compute `[Re(rho_perp), Im(rho_perp)]` with `alpha`-aligned `V_100k` residual."""
    N = V1.shape[0]
    out = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        sid = int(sids[i])
        r1, r2 = Vref1[sid], Vref2[sid]
        cal = calibrate_ci_complex(V1[i], V2[i], r1, r2)
        v2_res, _ = align_alpha_complex(V2[i], r2, normalize=False)
        wi = np.minimum(1.0, clip_abs / np.maximum(np.abs(cal["c_i"]), 1e-30))
        a = wi * v2_res
        b = wi * cal["ddv_fd_c"]
        den = max(float(np.vdot(a, a).real), 1e-30)
        rho = np.vdot(a, b) / den
        out[i, 0] = float(np.clip(rho.real, -rho_clip, rho_clip))
        out[i, 1] = float(np.clip(rho.imag, -rho_clip, rho_clip))
    return out


def _compute_xy_targets(ds: Gate0Dataset) -> Tuple[np.ndarray, float, float, float]:
    pos_all = ds.label_bin == 1
    cx_ref = 0.5 * (float(ds.extent_mm[0]) + float(ds.extent_mm[1]))
    cy_ref = 0.5 * (float(ds.extent_mm[2]) + float(ds.extent_mm[3]))
    xy_scale = 0.5 * max(
        float(ds.extent_mm[1] - ds.extent_mm[0]),
        float(ds.extent_mm[3] - ds.extent_mm[2]),
        1.0,
    )
    y_xy = np.zeros((ds.n_samples, 2), dtype=np.float64)
    y_xy[pos_all, 0] = np.clip((ds.lesion_xyz_r[pos_all, 0] - cx_ref) / xy_scale, -1.0, 1.0)
    y_xy[pos_all, 1] = np.clip((ds.lesion_xyz_r[pos_all, 1] - cy_ref) / xy_scale, -1.0, 1.0)
    return y_xy, cx_ref, cy_ref, xy_scale


def _duplicate_xyz_mask_for_test(ds: Gate0Dataset, test_sid: int) -> np.ndarray:
    """Return boolean mask over `test_sid` positive rows indicating (x,y,z) NOT seen in other sids."""
    pos = ds.label_bin == 1
    other_coords = {
        tuple(np.round(row, 6))
        for row in ds.lesion_xyz_r[(ds.subject_id != test_sid) & pos, :3]
    }
    te_pos_coords = ds.lesion_xyz_r[(ds.subject_id == test_sid) & pos, :3]
    return np.array([tuple(np.round(row, 6)) not in other_coords for row in te_pos_coords], dtype=bool)


class SideChannelCircCNN(SharedEquivCircCNN):
    """Pure-NumPy subclass appending optional side-channel features strictly to `2cls` head.

    When `extra_2cls_dim == 0`, behaves identically to `SharedEquivCircCNN`.
    `bin`, `s8`, and `xy` heads never consume `X_extra`, preserving `bin` zero/WN FPR safety.
    """

    def __init__(
        self,
        C_in: int = 24,
        hidden_ch: int = 8,
        include_xy: bool = True,
        extra_2cls_dim: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(C_in=C_in, hidden_ch=hidden_ch, include_xy=include_xy, seed=seed)
        self.extra_2cls_dim = int(extra_2cls_dim)
        if self.extra_2cls_dim > 0:
            rng = np.random.default_rng(seed + 999)
            in_c = 2 * self.H2 + self.extra_2cls_dim
            self.params["Wc1"] = rng.normal(0.0, np.sqrt(2.0 / in_c), size=(in_c, self.Hh))

    def forward_cache_ext(
        self, X: np.ndarray, X_extra: Optional[np.ndarray] = None
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        if self.extra_2cls_dim == 0:
            return self.forward_cache(X)
        Xf = self._validate_ring_input(X, "X").astype(np.float64, copy=False)
        B = Xf.shape[0]
        if X_extra is None or X_extra.shape != (B, self.extra_2cls_dim):
            raise ValueError(f"Expected X_extra shape ({B}, {self.extra_2cls_dim})")
        z1, cols1 = _circ_conv_fwd(Xf, self.params["W1"], self.params["b1"])
        a1 = np.maximum(z1, 0.0)
        z2, cols2 = _circ_conv_fwd(a1, self.params["W2"], self.params["b2"])
        a2 = np.maximum(z2, 0.0)

        p_mean = a2.mean(axis=1)
        idx_max = np.argmax(a2, axis=1)
        p_max = np.take_along_axis(a2, idx_max[:, None, :], axis=1)[:, 0, :]
        feat_pool = np.concatenate([p_mean, p_max], axis=1)

        zh_b = feat_pool @ self.params["Wb1"] + self.params["bb1"]
        ah_b = np.maximum(zh_b, 0.0)
        out_b = (ah_b @ self.params["Wb2"] + self.params["bb2"])[:, 0]

        feat_c = np.concatenate([feat_pool, X_extra], axis=1)
        zh_c = feat_c @ self.params["Wc1"] + self.params["bc1"]
        ah_c = np.maximum(zh_c, 0.0)
        out_c = (ah_c @ self.params["Wc2"] + self.params["bc2"])[:, 0]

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
            "zh_b": zh_b,
            "ah_b": ah_b,
            "feat_c": feat_c,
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

    def loss_and_grads_ext(
        self,
        X: np.ndarray,
        yb: np.ndarray,
        yc: np.ndarray,
        ys: np.ndarray,
        yxy: np.ndarray,
        X_extra: Optional[np.ndarray] = None,
        *,
        w_bin: float = 1.0,
        w_2cls: float = 0.6,
        w_s8: float = 0.7,
        w_xy: float = 0.8,
        pos_wb: float = 1.0,
        pos_wc: float = 1.0,
        wd: float = WD,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        if self.extra_2cls_dim == 0:
            tot, grads, _ = self.loss_and_grads(
                X, yb, yc, ys, yxy,
                w_bin=w_bin, w_2cls=w_2cls, w_s8=w_s8, w_xy=w_xy,
                pos_weight_bin=pos_wb, pos_weight_2cls=pos_wc, weight_decay=wd,
            )
            return tot, grads

        outs, c = self.forward_cache_ext(X, X_extra)
        B = X.shape[0]
        ma = yb > 0.5
        n_a = int(np.sum(ma))
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        da2 = np.zeros((B, 16, self.H2), dtype=np.float64)
        losses = {"bin": 0.0, "2cls": 0.0, "s8": 0.0, "xy": 0.0}

        pb = _sigmoid(outs["bin"])
        wb = np.where(ma, pos_wb, 1.0)
        losses["bin"] = float(np.mean(wb * (np.logaddexp(0.0, outs["bin"]) - yb * outs["bin"])))
        dlog_b = (w_bin * wb * (pb - yb) / B)[:, None]
        grads["Wb2"] = c["ah_b"].T @ dlog_b
        grads["bb2"] = dlog_b.sum(axis=0)
        dzh_b = (dlog_b @ self.params["Wb2"].T) * (c["zh_b"] > 0.0)
        grads["Wb1"] = c["feat_pool"].T @ dzh_b
        grads["bb1"] = dzh_b.sum(axis=0)
        dfeat_p = dzh_b @ self.params["Wb1"].T

        if n_a > 0 and w_2cls > 0.0:
            mc = ma & (yc >= 0.0)
            n_c = int(np.sum(mc))
            if n_c > 0:
                lg_c = outs["2cls"][mc]
                yt_c = yc[mc]
                pc = _sigmoid(lg_c)
                wc = np.where(yt_c > 0.5, pos_wc, 1.0)
                losses["2cls"] = float(np.mean(wc * (np.logaddexp(0.0, lg_c) - yt_c * lg_c)))
                dlog_c = np.zeros((B, 1), dtype=np.float64)
                dlog_c[mc, 0] = w_2cls * wc * (pc - yt_c) / n_c
                grads["Wc2"] = c["ah_c"].T @ dlog_c
                grads["bc2"] = dlog_c.sum(axis=0)
                dzh_c = (dlog_c @ self.params["Wc2"].T) * (c["zh_c"] > 0.0)
                grads["Wc1"] = c["feat_c"].T @ dzh_c
                grads["bc1"] = dzh_c.sum(axis=0)
                dfeat_p = dfeat_p + (dzh_c @ self.params["Wc1"].T)[:, : 2 * self.H2]

        da2 += (dfeat_p[:, : self.H2] / 16.0)[:, None, :]
        np.add.at(
            da2,
            (np.arange(B)[:, None], c["idx_max"], np.arange(self.H2)[None, :]),
            dfeat_p[:, self.H2 :],
        )

        if n_a > 0 and w_s8 > 0.0:
            probs_s = _softmax(outs["s8"][ma], axis=1)
            yi_s = ys[ma].astype(np.int64)
            losses["s8"] = float(-np.mean(np.log(np.clip(probs_s[np.arange(n_a), yi_s], 1e-12, 1.0))))
            dlog_sa = probs_s.copy()
            dlog_sa[np.arange(n_a), yi_s] -= 1.0
            dlog_sf = np.zeros((B, 8), dtype=np.float64)
            dlog_sf[ma] = w_s8 * dlog_sa / n_a
            dlog_s2 = dlog_sf.reshape(B * 8, 1)
            grads["Ws2"] = c["ah_s"].T @ dlog_s2
            grads["bs2"] = dlog_s2.sum(axis=0)
            dzh_s = (dlog_s2 @ self.params["Ws2"].T) * (c["zh_s"] > 0.0)
            grads["Ws1"] = c["feat_s"].T @ dzh_s
            grads["bs1"] = dzh_s.sum(axis=0)
            dfs = (dzh_s @ self.params["Ws1"].T).reshape(B, 8, 2 * self.H2)
            np.add.at(da2, (slice(None), self.sector_pairs[:, 0], slice(None)), dfs[:, :, : self.H2])
            np.add.at(da2, (slice(None), self.sector_pairs[:, 1], slice(None)), dfs[:, :, self.H2 :])

        if self.include_xy and n_a > 0 and w_xy > 0.0:
            diff_a = outs["xy"][ma] - yxy[ma]
            losses["xy"] = float(0.5 * np.mean(np.sum(diff_a ** 2, axis=1)))
            dout_x = np.zeros((B, 2), dtype=np.float64)
            dout_x[ma] = w_xy * diff_a / n_a
            dwr = dout_x @ self.unit_vecs.T
            att, rad = c["att"], c["rad"]
            datt = dwr * rad
            drad = dwr * att
            dot = np.sum(datt * att, axis=1, keepdims=True)
            draw = np.stack([att * (datt - dot), drad * rad * (1.0 - rad)], axis=2).reshape(B * 16, 2)
            grads["Wx2"] = c["ah_x"].T @ draw
            grads["bx2"] = draw.sum(axis=0)
            dzh_x = (draw @ self.params["Wx2"].T) * (c["zh_x"] > 0.0)
            grads["Wx1"] = c["feat_x"].T @ dzh_x
            grads["bx1"] = dzh_x.sum(axis=0)
            da2 += (dzh_x @ self.params["Wx1"].T).reshape(B, 16, self.H2)

        dz2 = da2 * (c["z2"] > 0.0)
        da1, dW2, db2 = _circ_conv_bwd(dz2, c["cols2"], self.params["W2"], 16)
        dz1 = da1 * (c["z1"] > 0.0)
        _, dW1, db1 = _circ_conv_bwd(dz1, c["cols1"], self.params["W1"], 16)
        grads["W2"], grads["b2"] = dW2, db2
        grads["W1"], grads["b1"] = dW1, db1

        tot = w_bin * losses["bin"] + w_2cls * losses["2cls"] + w_s8 * losses["s8"] + w_xy * losses["xy"]
        if wd > 0.0:
            for k in self.params:
                if k.startswith("W"):
                    tot += 0.5 * wd * float(np.sum(self.params[k] ** 2))
                    grads[k] = grads[k] + wd * self.params[k]
        return float(tot), grads

    def fit_ext(
        self,
        X_tr_raw: np.ndarray,
        yb_tr: np.ndarray,
        yc_tr: np.ndarray,
        ys_tr: np.ndarray,
        yxy_tr: np.ndarray,
        X_va_raw: np.ndarray,
        yb_va: np.ndarray,
        yc_va: np.ndarray,
        ys_va: np.ndarray,
        yxy_va: np.ndarray,
        ex_tr: Optional[np.ndarray] = None,
        ex_va: Optional[np.ndarray] = None,
        *,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        lr: float = LR,
        w_2cls: float = 0.6,
        seed: int = 42,
    ) -> int:
        if self.extra_2cls_dim == 0:
            hist = self.fit(
                X_tr_raw, yb_tr, yc_tr, ys_tr, yxy_tr,
                X_va_raw, yb_va, yc_va, ys_va, yxy_va,
                epochs=epochs, batch_size=batch_size, lr=lr, w_2cls=w_2cls, seed=seed,
            )
            return int(np.argmin([h["val_loss"] for h in hist])) + 1

        rng = np.random.default_rng(seed)
        self.input_scale = float(1.0 / max(float(np.std(X_tr_raw)), 1e-12))
        Xtr = X_tr_raw * self.input_scale
        Xva = X_va_raw * self.input_scale
        pos_wb = float(max(int(np.sum(yb_tr == 0)), 1) / max(int(np.sum(yb_tr == 1)), 1))
        mc_tr = (yb_tr == 1) & (yc_tr >= 0)
        pos_wc = float(max(int(np.sum(yc_tr[mc_tr] == 0)), 1) / max(int(np.sum(yc_tr[mc_tr] == 1)), 1))
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        b1, b2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_vl = float("inf")
        best_p = self.get_params()
        best_ep = 1
        N = Xtr.shape[0]
        for ep in range(1, epochs + 1):
            lr_t = lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(epochs, 1))))
            perm = rng.permutation(N)
            for s in range(0, N, batch_size):
                bi = perm[s : s + batch_size]
                _, grads = self.loss_and_grads_ext(
                    Xtr[bi], yb_tr[bi].astype(float), yc_tr[bi].astype(float),
                    ys_tr[bi].astype(float), yxy_tr[bi], ex_tr[bi],
                    w_2cls=w_2cls, pos_wb=pos_wb, pos_wc=pos_wc, wd=WD,
                )
                step += 1
                bc1 = 1.0 - b1 ** step
                bc2 = 1.0 - b2 ** step
                for k in self.params:
                    m[k] = b1 * m[k] + (1.0 - b1) * grads[k]
                    v[k] = b2 * v[k] + (1.0 - b2) * (grads[k] ** 2)
                    self.params[k] -= lr_t * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)
            vl, _ = self.loss_and_grads_ext(
                Xva, yb_va.astype(float), yc_va.astype(float),
                ys_va.astype(float), yxy_va, ex_va,
                w_2cls=w_2cls, pos_wb=1.0, pos_wc=1.0, wd=0.0,
            )
            if vl < best_vl:
                best_vl = vl
                best_p = self.get_params()
                best_ep = ep
        self.params = best_p
        return best_ep

    def predict_ext(self, X_raw: np.ndarray, X_extra: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        if self.extra_2cls_dim == 0:
            return self.predict(X_raw)
        outs, _ = self.forward_cache_ext(X_raw * self.input_scale, X_extra)
        return {
            "bin": _sigmoid(outs["bin"]),
            "2cls": _sigmoid(outs["2cls"]),
            "s8": _softmax(outs["s8"], axis=1),
            "xy": outs["xy"],
        }

    def forward_int8_sim_ext(
        self, X_raw: np.ndarray, X_extra: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        if self.extra_2cls_dim == 0:
            return self.forward_int8_sim(X_raw)
        qp = self.quantize_int8_sim()
        Xr = self._validate_ring_input(X_raw, "X_raw")
        Xs = (Xr * self.input_scale).astype(np.float32)
        Xe = np.asarray(X_extra, dtype=np.float32)
        B = Xs.shape[0]
        ob = np.empty((B,), dtype=np.float32)
        oc = np.empty((B,), dtype=np.float32)
        os8 = np.empty((B, 8), dtype=np.float32)
        oxy = np.empty((B, 2), dtype=np.float32)

        def _conv_q(x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
            Wq, sW, b = qe
            k, c_in, c_out = Wq.shape
            pad = k // 2
            xp = np.concatenate([x_f[-pad:], x_f, x_f[:pad]], axis=0) if pad > 0 else x_f
            cols = np.concatenate([xp[i : i + 16] for i in range(k)], axis=1)
            cq, sA = _quant_sym_int8_tensor(cols)
            acc = cq.astype(np.int32) @ Wq.reshape(k * c_in, c_out).astype(np.int32)
            return np.maximum(acc.astype(np.float32) * (sA * sW) + b, 0.0)

        def _lin_q(x_f: np.ndarray, qe: Tuple[np.ndarray, np.ndarray, np.ndarray], relu: bool) -> np.ndarray:
            Wq, sW, b = qe
            xq, sA = _quant_sym_int8_tensor(x_f)
            acc = xq.astype(np.int32) @ Wq.astype(np.int32)
            y = acc.astype(np.float32) * (sA * sW) + b
            return np.maximum(y, 0.0) if relu else y

        for n in range(B):
            a1 = _conv_q(Xs[n], qp["W1"])
            a2 = _conv_q(a1, qp["W2"])
            fp = np.concatenate([a2.mean(axis=0), a2.max(axis=0)])[None, :]
            fc = np.concatenate([fp, Xe[n : n + 1]], axis=1)
            ob[n] = _lin_q(_lin_q(fp, qp["Wb1"], True), qp["Wb2"], False)[0, 0]
            oc[n] = _lin_q(_lin_q(fc, qp["Wc1"], True), qp["Wc2"], False)[0, 0]
            fs = np.concatenate([a2[self.sector_pairs[:, 0]], a2[self.sector_pairs[:, 1]]], axis=1)
            os8[n] = _lin_q(_lin_q(fs, qp["Ws1"], True), qp["Ws2"], False)[:, 0]
            raw = _lin_q(_lin_q(a2, qp["Wx1"], True), qp["Wx2"], False)
            att = _softmax(raw[:, 0].astype(np.float64))[None, :]
            rad = _sigmoid(raw[:, 1].astype(np.float64))[None, :]
            oxy[n] = ((att * rad) @ self.unit_vecs).astype(np.float32)[0]

        return {
            "bin": _sigmoid(ob.astype(np.float64)),
            "2cls": _sigmoid(oc.astype(np.float64)),
            "s8": _softmax(os8.astype(np.float64), axis=1),
            "xy": oxy.astype(np.float64),
        }


def _prepare_and_train(
    ds: Gate0Dataset,
    proto: str,
    cand: str,
    tr_sids: Tuple[int, ...],
    va_sids: Tuple[int, ...],
    te_sids: Tuple[int, ...],
    seed: int,
    *,
    shuffle_train_2cls: bool = False,
) -> Dict[str, Any]:
    sp = split_disjoint_subjects(ds.subject_id, train_subjects=tr_sids, val_subjects=va_sids, test_subjects=te_sids)
    m_tr, m_va, m_te = sp["train"], sp["val"], sp["test"]

    use_clip = cand in ("A4c_clip_w15", "B1_clip_rho")
    X_raw = (
        compute_clipped_fd(ds.V_10k, ds.V_100k, ds.V_ref_10k, ds.V_ref_100k, ds.subject_id, CLIP_ABS)
        if use_clip
        else compute_calibrated_fd_features(ds)
    )
    X_all = reorder_std_to_rel_if_needed(X_raw, protocol=proto, sensor_type="ring_g2a")
    U_nuis = fit_train_null_pperp(X_all[m_tr], ds.label_bin[m_tr], max_rank=12)
    X_proj = apply_pperp_real(X_all, U_nuis)
    R_all = make_ring_tensor(X_proj, protocol=proto, normalize_l2=False)

    y_xy, cx_ref, cy_ref, xy_scale = _compute_xy_targets(ds)
    y2_fit = ds.label_2cls.copy()
    if shuffle_train_2cls:
        rng_sh = np.random.default_rng(seed + 12345)
        tr_pos_idx = np.where(m_tr & (ds.label_bin == 1))[0]
        y2_fit[tr_pos_idx] = rng_sh.permutation(y2_fit[tr_pos_idx])

    ex_tr = ex_va = ex_te = None
    extra_dim = 0
    rho_mu = rho_sd = None
    if cand == "B1_clip_rho":
        rho = compute_rho_perp_2d(ds.V_10k, ds.V_100k, ds.V_ref_10k, ds.V_ref_100k, ds.subject_id, CLIP_ABS)
        tr_p_mask = m_tr & (ds.label_bin == 1)
        rho_mu = rho[tr_p_mask].mean(axis=0, keepdims=True)
        rho_sd = np.maximum(rho[tr_p_mask].std(axis=0, keepdims=True), 1e-6)
        rho_s = (rho - rho_mu) / rho_sd
        ex_tr, ex_va, ex_te = rho_s[m_tr], rho_s[m_va], rho_s[m_te]
        extra_dim = 2

    w_2cls = 1.5 if cand == "A4c_clip_w15" else 0.6
    model = SideChannelCircCNN(C_in=int(R_all.shape[2]), hidden_ch=8, include_xy=True, extra_2cls_dim=extra_dim, seed=seed)
    best_ep = model.fit_ext(
        R_all[m_tr], ds.label_bin[m_tr], y2_fit[m_tr], ds.sector8[m_tr], y_xy[m_tr],
        R_all[m_va], ds.label_bin[m_va], ds.label_2cls[m_va], ds.sector8[m_va], y_xy[m_va],
        ex_tr=ex_tr, ex_va=ex_va, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LR, w_2cls=w_2cls, seed=seed,
    )

    tr_fp = model.predict_ext(R_all[m_tr], ex_tr)
    va_fp = model.predict_ext(R_all[m_va], ex_va)
    te_fp = model.predict_ext(R_all[m_te], ex_te)
    va_i8 = model.forward_int8_sim_ext(R_all[m_va], ex_va)
    te_i8 = model.forward_int8_sim_ext(R_all[m_te], ex_te)

    # Calibrated detection threshold strictly on validation nulls
    va_null = ds.label_bin[m_va] == 0
    ths = fit_null_thresholds(va_i8["bin"][va_null], ds.subject_id[m_va][va_null], alpha=0.05)
    th_val = float(ths.get("shape_max95_Mval", ths.get("val_th_95", 0.0)))

    te_yb = ds.label_bin[m_te]
    te_pos, te_neg = te_yb == 1, te_yb == 0
    tr_pos, va_pos = ds.label_bin[m_tr] == 1, ds.label_bin[m_va] == 1
    diag = evaluate_threshold_diagnostics(
        te_i8["bin"][te_pos], te_i8["bin"][te_neg], th_val, neg_shape_ids=ds.subject_id[m_te][te_neg]
    )
    auroc_i8 = float(_roc_auc_binary(te_yb, te_i8["bin"]))

    y2_tr_p = y2_fit[m_tr][tr_pos]
    y2_va_p = ds.label_2cls[m_va][va_pos]
    y2_te_p = ds.label_2cls[m_te][te_pos]
    p2_tr_fp = tr_fp["2cls"][tr_pos]
    p2_va_fp = va_fp["2cls"][va_pos]
    p2_te_fp = te_fp["2cls"][te_pos]
    p2_te_i8 = te_i8["2cls"][te_pos]

    pred2_i8 = (p2_te_i8 >= 0.5).astype(np.int64)
    pred2_fp = (p2_te_fp >= 0.5).astype(np.int64)
    r0_i8 = float(np.mean(pred2_i8[y2_te_p == 0] == 0))
    r1_i8 = float(np.mean(pred2_i8[y2_te_p == 1] == 1))
    bal2_i8 = 0.5 * (r0_i8 + r1_i8)
    bal2_fp = _bal2(y2_te_p, pred2_fp)
    auc2_i8 = float(_roc_auc_binary(y2_te_p, p2_te_i8))
    auc2_fp = float(_roc_auc_binary(y2_te_p, p2_te_fp))
    tr_bal2_fp = _bal2(y2_tr_p, (p2_tr_fp >= 0.5).astype(np.int64))
    va_bal2_fp = _bal2(y2_va_p, (p2_va_fp >= 0.5).astype(np.int64))
    tr_auc2_fp = float(_roc_auc_binary(y2_tr_p, p2_tr_fp))
    va_auc2_fp = float(_roc_auc_binary(y2_va_p, p2_va_fp))

    # Non-duplicate (x, y, z) test subset bal2
    nd_mask = _duplicate_xyz_mask_for_test(ds, te_sids[0])
    nd_bal2_i8 = _bal2(y2_te_p[nd_mask], pred2_i8[nd_mask]) if (np.any(y2_te_p[nd_mask] == 0) and np.any(y2_te_p[nd_mask] == 1)) else None

    # Exact NL row (row 0 of te_pos only for test_sid==4)
    ex_nl_ok = bool(pred2_i8[0] == y2_te_p[0]) if te_sids[0] == 4 else None

    # Top-5 ||fd|| outlier rows on test positives (measured on unclipped fd for fair comparison)
    fd_unclip_te = np.linalg.norm(
        compute_calibrated_fd_features(ds)[m_te][te_pos], axis=1
    )
    top5_idx = np.argsort(fd_unclip_te)[-5:]
    top5_correct = int(np.sum(pred2_i8[top5_idx] == y2_te_p[top5_idx]))

    # Sector8 & PE (mm)
    p_s8 = np.argmax(te_i8["s8"], axis=1)
    t_s8 = ds.sector8[m_te]
    s8_acc = float(np.mean(p_s8[te_pos] == t_s8[te_pos]))
    d_sec = np.minimum((p_s8[te_pos] - t_s8[te_pos]) % 8, (t_s8[te_pos] - p_s8[te_pos]) % 8)
    s8_pm1 = float(np.mean(d_sec <= 1))
    pred_xy_mm = te_i8["xy"] * xy_scale + np.array([cx_ref, cy_ref])
    pe_med = float(np.median(np.linalg.norm(pred_xy_mm[te_pos] - ds.lesion_xyz_r[m_te][te_pos, :2], axis=1)))

    # Per-pathology counts
    pid_te_p = ds.pathology_id[m_te][te_pos]
    pid_counts: Dict[str, List[int]] = {}
    for pid_v in sorted(np.unique(pid_te_p).tolist()):
        mm = pid_te_p == pid_v
        pid_counts[str(int(pid_v))] = [int(np.sum(pred2_i8[mm] == y2_te_p[mm])), int(np.sum(mm))]

    # Zero & white-noise FPR audit on bin head (bin never consumes extra_2cls_dim)
    noise_std = float(np.std(R_all[m_va][va_null])) if np.any(va_null) else 1e-4
    wn_aud = audit_zero_and_white_noise_fpr(
        model, thresholds={"cal_th": th_val}, noise_std=max(noise_std, 1e-6),
        n_samples=100, use_int8_sim=True, seed=seed,
    )

    return {
        "model": model,
        "U_nuis": U_nuis,
        "rho_mu": rho_mu,
        "rho_sd": rho_sd,
        "metrics": {
            "te_sid": int(te_sids[0]),
            "va_sid": int(va_sids[0]),
            "seed": int(seed),
            "best_ep": int(best_ep),
            "auroc_i8": auroc_i8,
            "recall_cal": float(diag["recall"]),
            "spec_cal": float(diag["spec"]),
            "bal2_i8": bal2_i8,
            "r0_i8": r0_i8,
            "r1_i8": r1_i8,
            "auc2_i8": auc2_i8,
            "bal2_fp64": bal2_fp,
            "auc2_fp64": auc2_fp,
            "max_abs_i8_fp64_2cls": float(np.max(np.abs(p2_te_i8 - p2_te_fp))),
            "mean_abs_i8_fp64_2cls": float(np.mean(np.abs(p2_te_i8 - p2_te_fp))),
            "tr_bal2_fp64": tr_bal2_fp,
            "va_bal2_fp64": va_bal2_fp,
            "tr_auc2_fp64": tr_auc2_fp,
            "va_auc2_fp64": va_auc2_fp,
            "gap_tr_te_bal2": float(tr_bal2_fp - bal2_fp),
            "gap_va_te_bal2": float(va_bal2_fp - bal2_fp),
            "nd_bal2_i8": nd_bal2_i8,
            "nd_n": int(np.sum(nd_mask)),
            "ex_nl_ok": ex_nl_ok,
            "top5_fd_correct": top5_correct,
            "s8_acc": s8_acc,
            "s8_pm1": s8_pm1,
            "pe_median_mm": pe_med,
            "prob_zero": float(wn_aud["prob_zero"]),
            "wn_fpr": float(wn_aud["white_noise_fpr"]["cal_th"]),
            "flagged": bool(wn_aud["flagged"]),
            "pid_counts": pid_counts,
        },
    }


def _cv_worker(args: Tuple[str, str, str, str, int, int]) -> Tuple[str, str, str, Dict[str, Any]]:
    nm, suf, proto, cand, fold, seed = args
    ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}{suf}.npz")
    te_sid = fold
    va_sid = (fold + 1) % 5
    tr_sids = tuple(s for s in range(5) if s not in (te_sid, va_sid))
    out = _prepare_and_train(ds, proto, cand, tr_sids, (va_sid,), (te_sid,), seed=seed)
    return (nm, proto, cand, out["metrics"])


def _verify_equivariance_and_footprint() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(77)
    equiv: Dict[str, Any] = {}
    for proto in ("opp_unique_d8", "skip5_d6"):
        pairs_std = build_protocol_pairs(proto, n_el=16, rel_order=False)
        M = len(pairs_std)
        pi1, sv1 = build_channel_perm_from_pairs(pairs_std, lambda e: (e - 1) % 16)
        pi2, sv2 = build_channel_perm_from_pairs(pairs_std, lambda e: (e - 2) % 16)
        r1 = rng.normal(size=(1, M)) + 1j * rng.normal(size=(1, M))
        r2 = rng.normal(size=(1, M)) + 1j * rng.normal(size=(1, M))
        # Create one zero-crossing channel so |c_i| clip actually activates
        r1[0, 3] = 0.2 * r1[0, 3]
        v1 = r1 + 0.02 * (rng.normal(size=(1, M)) + 1j * rng.normal(size=(1, M)))
        v2 = r2 + 0.02 * (rng.normal(size=(1, M)) + 1j * rng.normal(size=(1, M)))

        def _pack(va1, va2, ra1, ra2):
            x_cl = compute_clipped_fd(va1, va2, ra1, ra2, np.array([0]), CLIP_ABS)
            x_rl = reorder_std_to_rel_if_needed(x_cl, protocol=proto, sensor_type="ring_g2a")
            R = make_ring_tensor(x_rl, protocol=proto, normalize_l2=False)
            rh = compute_rho_perp_2d(va1, va2, ra1, ra2, np.array([0]), CLIP_ABS)
            return R, rh

        R0, rh0 = _pack(v1, v2, r1, r2)
        R1, rh1 = _pack(v1[:, pi1] * sv1, v2[:, pi1] * sv1, r1[:, pi1] * sv1, r2[:, pi1] * sv1)
        R2, rh2 = _pack(v1[:, pi2] * sv2, v2[:, pi2] * sv2, r1[:, pi2] * sv2, r2[:, pi2] * sv2)

        m_b1 = SideChannelCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=5)
        o0, _ = m_b1.forward_cache_ext(R0, rh0)
        o1, _ = m_b1.forward_cache_ext(R1, rh1)
        o2, _ = m_b1.forward_cache_ext(R2, rh2)
        ang = 2.0 * np.pi / 16.0
        rot_xy = np.array([
            o0["xy"][0, 0] * np.cos(ang) - o0["xy"][0, 1] * np.sin(ang),
            o0["xy"][0, 0] * np.sin(ang) + o0["xy"][0, 1] * np.cos(ang),
        ])
        # Verify bin head parity against base SharedEquivCircCNN copy (same trunk & bin weights)
        m_ref = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, seed=5)
        ref_params = m_ref.get_params()
        for pk in ref_params:
            if pk != "Wc1":
                ref_params[pk] = m_b1.params[pk].copy()
        m_ref.set_params(ref_params, input_scale=m_b1.input_scale)
        o0_base, _ = m_ref.forward_cache(R0)
        equiv[proto] = {
            "bin_shift1_max_err": float(np.max(np.abs(o0["bin"] - o1["bin"]))),
            "cls2_shift1_max_err": float(np.max(np.abs(o0["2cls"] - o1["2cls"]))),
            "rho_shift1_max_err": float(np.max(np.abs(rh0 - rh1))),
            "s8_shift2_max_err": float(np.max(np.abs(o2["s8"] - np.roll(o0["s8"], 1, axis=1)))),
            "xy_shift1_max_err": float(np.max(np.abs(o1["xy"][0] - rot_xy))),
            "b1_bin_vs_base_max_err": float(np.max(np.abs(o0["bin"] - o0_base["bin"]))),
        }

    # Exact deployment cost + desktop CPU latency
    costs: Dict[str, Any] = {}
    X_bench = rng.normal(size=(1, 16, 24)).astype(np.float64)
    Xe_bench = rng.normal(size=(1, 2)).astype(np.float64)
    for cand, ex_dim in (("C0_baseline", 0), ("A4c_clip_w15", 0), ("B1_clip_rho", 2)):
        mdl = SideChannelCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=ex_dim, seed=42)
        fp = mdl.estimate_int8_bytes_and_macs()
        extra_scalar_bytes = 16 if ex_dim > 0 else 0  # float32 mean(2)+std(2) = 16 B
        # Warmup & desktop CPU timing (NOT MCU timing!)
        for _ in range(10):
            _ = mdl.forward_int8_sim_ext(X_bench, Xe_bench if ex_dim > 0 else None)
        t0 = time.perf_counter()
        n_rep = 200
        for _ in range(n_rep):
            _ = mdl.forward_int8_sim_ext(X_bench, Xe_bench if ex_dim > 0 else None)
        dt_ms = 1000.0 * (time.perf_counter() - t0) / n_rep
        costs[cand] = {
            "est_int8_bytes_4head": int(fp["est_int8_bytes_4head"]),
            "extra_scaler_bytes_fp32": int(extra_scalar_bytes),
            "total_est_bytes_4head": int(fp["est_int8_bytes_4head"] + extra_scalar_bytes),
            "macs_4head_worst": int(fp["macs_4head_worst"]),
            "extra_preprocessing": (
                "none (identical ddv_fd_c)"
                if cand == "C0_baseline"
                else (
                    "w_i=min(1,1.2/|c_i|) (M real multiplies)"
                    if cand == "A4c_clip_w15"
                    else "w_i clip + align_alpha_complex + vdot rho_perp (~6M real ops)"
                )
            ),
            "desktop_cpu_ms_per_frame_int8_sim": round(dt_ms, 4),
            "bytes_scope": ESTIMATED_INT8_BYTES_TAG,
            "eval_scope": SIMULATED_INT8_EVAL_TAG,
            "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
            "excludes_sram_activations": True,
        }
    return equiv, costs


def _run_drift_sensitivity_on_trained_models(locked_models: Dict[Tuple[str, str, str], Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate trained locked-split models (sid=4) under repo-grounded synthetic perturbations.

    Tagged strictly `SYNTHETIC_SENSITIVITY_CHECK` (not clinical/hardware measurements).
    """
    scenarios = [
        ("clean_72dB", 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0),
        ("cm_2pct_5deg", 0.02, 5.0, 0.0, 0.0, 0.0, None, 0.0),
        ("shared_ch_gain_0.5pct", 0.0, 0.0, 0.005, 0.0, 0.0, None, 0.0),
        ("shared_ch_gain_2.0pct", 0.0, 0.0, 0.02, 0.0, 0.0, None, 0.0),
        ("temporal_afe_0.5pct", 0.0, 0.0, 0.0, 0.005, 0.0, None, 0.0),
        ("async_phase_0.5deg", 0.0, 0.0, 0.0, 0.0, 0.5, None, 0.0),
        ("snr_60dB", 0.0, 0.0, 0.0, 0.0, 0.0, 60.0, 0.0),
        ("phase_quant_1deg", 0.0, 0.0, 0.0, 0.0, 0.0, None, 1.0),
    ]
    out: Dict[str, Any] = {}
    for nm in ("thigh_ring", "forearm_ring", "thorax_ring", "cranial_ring"):
        ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}.npz")
        m_te = ds.subject_id == 4
        te_pos = ds.label_bin[m_te] == 1
        y2_te = ds.label_2cls[m_te][te_pos]
        M = ds.n_channels
        nm_res: Dict[str, Any] = {}
        for cand in CANDIDATES:
            bundle = locked_models[(nm, "opp_unique_d8", cand)]
            model: SideChannelCircCNN = bundle["model"]
            U_nuis: np.ndarray = bundle["U_nuis"]
            rho_mu = bundle["rho_mu"]
            rho_sd = bundle["rho_sd"]
            use_clip = cand in ("A4c_clip_w15", "B1_clip_rho")
            cand_res: Dict[str, Any] = {}
            for s_idx, (sname, cm_s, cm_deg, ai_s, tm_afe, async_deg, snr_db, ph_q) in enumerate(scenarios):
                rng = np.random.default_rng(700 + s_idx)
                V1 = ds.V_10k[m_te].copy()
                V2 = ds.V_100k[m_te].copy()
                n_s = V1.shape[0]
                if cm_s > 0.0:
                    mc = (1.0 + rng.normal(0.0, cm_s, size=(n_s, 1))) * np.exp(
                        1j * rng.normal(0.0, np.deg2rad(cm_deg), size=(n_s, 1))
                    )
                    V1 *= mc
                    V2 *= mc
                if ai_s > 0.0:
                    ai = 1.0 + rng.normal(0.0, ai_s, size=(n_s, M))
                    V1 *= ai
                    V2 *= ai
                if tm_afe > 0.0:
                    V1 *= 1.0 + tm_afe * (rng.normal(size=(n_s, M)) + 1j * rng.normal(size=(n_s, M)))
                    V2 *= 1.0 + tm_afe * (rng.normal(size=(n_s, M)) + 1j * rng.normal(size=(n_s, M)))
                if async_deg > 0.0:
                    ph = rng.normal(0.0, np.deg2rad(async_deg), size=(n_s, 1))
                    V2 *= np.exp(1j * ph)
                if snr_db is not None:
                    sl = 10.0 ** (-snr_db / 20.0)
                    V1 += (sl * np.linalg.norm(ds.V_ref_10k[4]) / np.sqrt(2.0 * M)) * (
                        rng.normal(size=(n_s, M)) + 1j * rng.normal(size=(n_s, M))
                    )
                    V2 += (sl * np.linalg.norm(ds.V_ref_100k[4]) / np.sqrt(2.0 * M)) * (
                        rng.normal(size=(n_s, M)) + 1j * rng.normal(size=(n_s, M))
                    )
                if ph_q > 0.0:
                    step = np.deg2rad(ph_q)
                    V1 = np.abs(V1) * np.exp(1j * np.round(np.angle(V1) / step) * step)
                    V2 = np.abs(V2) * np.exp(1j * np.round(np.angle(V2) / step) * step)

                sids_te = ds.subject_id[m_te]
                if use_clip:
                    Xr = compute_clipped_fd(V1, V2, ds.V_ref_10k, ds.V_ref_100k, sids_te, CLIP_ABS)
                else:
                    Xr = np.zeros((n_s, 2 * M), dtype=np.float64)
                    for i in range(n_s):
                        r1, r2 = ds.V_ref_10k[4], ds.V_ref_100k[4]
                        cal = calibrate_ci_complex(V1[i], V2[i], r1, r2)
                        n2 = max(float(np.linalg.norm(r2)), 1e-30)
                        z = cal["ddv_fd_c"] / n2
                        Xr[i, :M] = z.real
                        Xr[i, M:] = z.imag
                Xr = reorder_std_to_rel_if_needed(Xr, protocol="opp_unique_d8", sensor_type="ring_g2a")
                Xp = apply_pperp_real(Xr, U_nuis)
                R_te = make_ring_tensor(Xp, protocol="opp_unique_d8", normalize_l2=False)
                ex_te = None
                if cand == "B1_clip_rho":
                    rh = compute_rho_perp_2d(V1, V2, ds.V_ref_10k, ds.V_ref_100k, sids_te, CLIP_ABS)
                    ex_te = (rh - rho_mu) / rho_sd
                pr = model.forward_int8_sim_ext(R_te, ex_te)
                b2 = _bal2(y2_te, (pr["2cls"][te_pos] >= 0.5).astype(np.int64))
                a2 = float(_roc_auc_binary(y2_te, pr["2cls"][te_pos]))
                cand_res[sname] = {"bal2_i8": round(b2, 4), "auc2_i8": round(a2, 4)}
            nm_res[cand] = cand_res
        out[nm] = nm_res
    return out


def main() -> None:
    t0_all = time.perf_counter()
    print("=== ring_g2a 2-class Validation (C0_baseline, A4c_clip_w15, B1_clip_rho) ===", flush=True)

    # 1. Exact equivariance & deployment cost / desktop CPU latency
    equiv, costs = _verify_equivariance_and_footprint()
    print("Equivariance verified:", json.dumps(equiv), flush=True)

    # 2. Locked Gate 0 split (train=0,1,2 -> val=3 -> test=4, seed=42) across all 10 pairs
    locked_summary: Dict[str, Any] = {}
    locked_models: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for nm in RING_NAMES:
        for suf, proto in PROTOCOLS:
            ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}{suf}.npz")
            key = f"{nm}|{proto}"
            locked_summary[key] = {}
            for cand in CANDIDATES:
                out = _prepare_and_train(ds, proto, cand, (0, 1, 2), (3,), (4,), seed=42)
                locked_models[(nm, proto, cand)] = out
                locked_summary[key][cand] = out["metrics"]

    # 3. Verify locked C0_baseline matches gate0_post_fix_summary.json exactly
    base_doc = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    max_repro_diff = 0.0
    for r in base_doc["results"]:
        if r["sensor"] == "ring_g2a":
            k = f"{r['pair']}|{r['protocol']}"
            d = abs(locked_summary[k]["C0_baseline"]["bal2_i8"] - float(r["bal2_i8"]))
            max_repro_diff = max(max_repro_diff, d)
    print(f"Locked C0_baseline vs gate0_post_fix_summary.json max|Δbal2| = {max_repro_diff:.6f}", flush=True)

    # 4. Full 5-fold subject-disjoint LOOSV x 3 seeds (42, 43, 44) across ALL 10 pairs
    tasks: List[Tuple[str, str, str, str, int, int]] = []
    for nm in RING_NAMES:
        for suf, proto in PROTOCOLS:
            for cand in CANDIDATES:
                for seed in CV_SEEDS:
                    for fold in range(5):
                        tasks.append((nm, suf, proto, cand, fold, seed))
    n_workers = min(8, os.cpu_count() or 1)
    print(f"Running {len(tasks)} LOOSV fits across {n_workers} workers...", flush=True)
    t_cv = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        cv_raw = list(ex.map(_cv_worker, tasks))
    print(f"LOOSV done in {time.perf_counter() - t_cv:.1f}s", flush=True)

    # Aggregate LOOSV stats + per-pathology error breakdown
    cv_agg: Dict[str, Any] = {}
    for nm in RING_NAMES:
        for _, proto in PROTOCOLS:
            key = f"{nm}|{proto}"
            cv_agg[key] = {}
            base_map = {
                (r[3]["te_sid"], r[3]["seed"]): r[3]["bal2_i8"]
                for r in cv_raw
                if r[0] == nm and r[1] == proto and r[2] == "C0_baseline"
            }
            for cand in CANDIDATES:
                sub = [r[3] for r in cv_raw if r[0] == nm and r[1] == proto and r[2] == cand]
                b2_i8 = np.array([m["bal2_i8"] for m in sub], dtype=np.float64)
                b2_fp = np.array([m["bal2_fp64"] for m in sub], dtype=np.float64)
                a2_i8 = np.array([m["auc2_i8"] for m in sub], dtype=np.float64)
                auroc = np.array([m["auroc_i8"] for m in sub], dtype=np.float64)
                spec = np.array([m["spec_cal"] for m in sub], dtype=np.float64)
                rec = np.array([m["recall_cal"] for m in sub], dtype=np.float64)
                s8 = np.array([m["s8_acc"] for m in sub], dtype=np.float64)
                s8p1 = np.array([m["s8_pm1"] for m in sub], dtype=np.float64)
                pe = np.array([m["pe_median_mm"] for m in sub], dtype=np.float64)
                gap_tr = np.array([m["gap_tr_te_bal2"] for m in sub], dtype=np.float64)
                gap_va = np.array([m["gap_va_te_bal2"] for m in sub], dtype=np.float64)
                nd_b2 = np.array([m["nd_bal2_i8"] for m in sub if m["nd_bal2_i8"] is not None], dtype=np.float64)
                deltas = np.array([m["bal2_i8"] - base_map[(m["te_sid"], m["seed"])] for m in sub], dtype=np.float64)
                wins = int(np.sum(deltas > 0.0))
                ties = int(np.sum(deltas == 0.0))
                # Fold-level means across 3 seeds (for clean 5-fold win count)
                fold_means = [
                    float(np.mean([m["bal2_i8"] for m in sub if m["te_sid"] == f])) for f in range(5)
                ]
                fold_base = [
                    float(np.mean([base_map[(f, s)] for s in CV_SEEDS])) for f in range(5)
                ]
                fold_wins = int(sum(1 for fm, fb in zip(fold_means, fold_base) if fm > fb))
                # Pool per-pathology counts
                pid_tot: Dict[str, List[int]] = {}
                for m in sub:
                    for pk, (ok, tot) in m["pid_counts"].items():
                        cur = pid_tot.setdefault(pk, [0, 0])
                        cur[0] += int(ok)
                        cur[1] += int(tot)
                pid_summary = {
                    pk: {"correct": v[0], "total": v[1], "acc": round(v[0] / max(v[1], 1), 4)}
                    for pk, v in sorted(pid_tot.items())
                }
                # Exact-NL subset (sid=4 across 3 seeds)
                nl_hits = [m["ex_nl_ok"] for m in sub if m["ex_nl_ok"] is not None]
                top5_ok = int(sum(m["top5_fd_correct"] for m in sub))
                top5_tot = 5 * len(sub)
                cv_agg[key][cand] = {
                    "n_fits": len(sub),
                    "bal2_i8_mean": round(float(b2_i8.mean()), 4),
                    "bal2_i8_std": round(float(b2_i8.std()), 4),
                    "bal2_i8_min": round(float(b2_i8.min()), 4),
                    "bal2_i8_max": round(float(b2_i8.max()), 4),
                    "delta_bal2_vs_C0": round(float(deltas.mean()), 4),
                    "wins_of_15": wins,
                    "ties_of_15": ties,
                    "fold_wins_of_5": fold_wins,
                    "auc2_i8_mean": round(float(a2_i8.mean()), 4),
                    "auc2_i8_std": round(float(a2_i8.std()), 4),
                    "bal2_fp64_mean": round(float(b2_fp.mean()), 4),
                    "max_i8_fp64_abs_diff": round(float(max(m["max_abs_i8_fp64_2cls"] for m in sub)), 4),
                    "mean_i8_fp64_abs_diff": round(float(np.mean([m["mean_abs_i8_fp64_2cls"] for m in sub])), 4),
                    "gap_tr_te_bal2_mean": round(float(gap_tr.mean()), 4),
                    "gap_va_te_bal2_mean": round(float(gap_va.mean()), 4),
                    "nd_bal2_i8_mean": round(float(nd_b2.mean()), 4) if len(nd_b2) else None,
                    "ex_nl_sid4_correct": f"{sum(nl_hits)}/{len(nl_hits)}",
                    "top5_fd_outlier_acc": round(top5_ok / max(top5_tot, 1), 4),
                    "auroc_i8_mean": round(float(auroc.mean()), 4),
                    "spec_cal_mean": round(float(spec.mean()), 4),
                    "recall_cal_mean": round(float(rec.mean()), 4),
                    "s8_acc_mean": round(float(s8.mean()), 4),
                    "s8_pm1_mean": round(float(s8p1.mean()), 4),
                    "pe_median_mm_mean": round(float(pe.mean()), 2),
                    "prob_zero_max": round(float(max(m["prob_zero"] for m in sub)), 4),
                    "wn_fpr_max": round(float(max(m["wn_fpr"] for m in sub)), 4),
                    "n_flagged": int(sum(1 for m in sub if m["flagged"])),
                    "best_ep_mean": round(float(np.mean([m["best_ep"] for m in sub])), 1),
                    "pid_breakdown": pid_summary,
                }

    # 5. Shuffled-label leakage check (locked split, seed=42, shuffle y_2cls on train positives ONLY)
    leakage: Dict[str, Any] = {}
    for nm in ("cranial_ring", "thigh_ring", "forearm_ring"):
        for suf, proto in PROTOCOLS:
            ds = load_gate0_dataset(DATA_DIR / f"gate0_{nm}{suf}.npz")
            key = f"{nm}|{proto}"
            leakage[key] = {}
            for cand in CANDIDATES:
                sh = _prepare_and_train(ds, proto, cand, (0, 1, 2), (3,), (4,), seed=42, shuffle_train_2cls=True)
                leakage[key][cand] = {
                    "bal2_i8": round(sh["metrics"]["bal2_i8"], 4),
                    "auc2_i8": round(sh["metrics"]["auc2_i8"], 4),
                }

    # 6. Synthetic drift / noise / phase-quantization sensitivity on trained locked models
    drift_sens = _run_drift_sensitivity_on_trained_models(locked_models)

    # Round floats inside locked_summary for compact clean JSON
    locked_clean: Dict[str, Any] = {}
    for key, cmap in locked_summary.items():
        locked_clean[key] = {}
        for cand, m in cmap.items():
            locked_clean[key][cand] = {
                k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()
            }

    total_wall = round(time.perf_counter() - t0_all, 1)
    payload: Dict[str, Any] = {
        "schema": "ring_2cls_ablation_summary_v1",
        "scope_tags": [
            ESTIMATED_INT8_BYTES_TAG,
            SIMULATED_INT8_EVAL_TAG,
            "DESKTOP_CPU_TIMING_ONLY",
            "SANDBOX_SINGLE_GEOMETRY",
            "NON_CLINICAL_PHANTOM",
            "MCU_NOT_YET_TESTED",
            "SYNTHETIC_SENSITIVITY_CHECK",
        ],
        "config": {
            "candidates": list(CANDIDATES),
            "candidate_scope_tags": {
                "C0_baseline": "PURE_FDEIT_BASELINE",
                "A4c_clip_w15": "PURE_FDEIT_IN_SCOPE_ZERO_COST",
                "B1_clip_rho": "DUAL_FD_PLUS_ALPHA_V2_RES_SAME_4_ARRAYS",
            },
            "clip_abs": CLIP_ABS,
            "rho_clip": RHO_CLIP,
            "w_2cls": {"C0_baseline": 0.6, "A4c_clip_w15": 1.5, "B1_clip_rho": 0.6},
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "wd": WD,
            "cv_scheme": "5-fold subject-disjoint LOOSV (3 train / 1 val / 1 test) x 3 seeds",
            "cv_seeds": list(CV_SEEDS),
            "locked_split": {"train_sids": [0, 1, 2], "val_sids": [3], "test_sids": [4], "seed": 42},
            "total_wall_s": total_wall,
        },
        "reproduction_check": {
            "vs_file": "eidors_pipeline/demo_outputs/gate0_post_fix_summary.json",
            "max_abs_delta_bal2_i8": round(max_repro_diff, 6),
        },
        "equivariance_check": equiv,
        "deployment_cost": costs,
        "loosv_5fold_x_3seeds": cv_agg,
        "locked_split_seed42": locked_clean,
        "shuffled_label_leakage_check": leakage,
        "synthetic_drift_sensitivity_locked_sid4": drift_sens,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSAVED -> {OUT_JSON.relative_to(REPO_ROOT)}  (total_wall={total_wall}s)", flush=True)

    # Compact console readout
    print("\n=== LOOSV 5-FOLD x 3-SEED SUMMARY (15 fits / cell, SIMULATED_INT8_EVAL) ===")
    for nm in RING_NAMES:
        for _, proto in PROTOCOLS:
            key = f"{nm}|{proto}"
            print(f"\n[{key}]")
            for cand in CANDIDATES:
                c = cv_agg[key][cand]
                print(
                    f"  {cand:14s}: bal2={c['bal2_i8_mean']:.4f}±{c['bal2_i8_std']:.4f} "
                    f"[{c['bal2_i8_min']:.4f},{c['bal2_i8_max']:.4f}] Δ={c['delta_bal2_vs_C0']:+.4f} "
                    f"w={c['wins_of_15']}/15(f{c['fold_wins_of_5']}/5) AUC2={c['auc2_i8_mean']:.4f} "
                    f"gap={c['gap_tr_te_bal2_mean']:+.3f} binA={c['auroc_i8_mean']:.4f} "
                    f"Sp={c['spec_cal_mean']:.3f} Rc={c['recall_cal_mean']:.3f} "
                    f"S8={c['s8_acc_mean']:.3f} PE={c['pe_median_mm_mean']:.1f}mm "
                    f"flg={c['n_flagged']}/15 wnFPRmax={c['wn_fpr_max']:.2f} "
                    f"p0max={c['prob_zero_max']:.3f} nd={c['nd_bal2_i8_mean']} exNL={c['ex_nl_sid4_correct']} "
                    f"top5={c['top5_fd_outlier_acc']:.2f}"
                )

    print("\n=== SHUFFLED-LABEL LEAKAGE CHECK (locked sid=4, seed=42) ===")
    for key, cmap in leakage.items():
        parts = [f"{c}: b2={v['bal2_i8']:.3f}/a2={v['auc2_i8']:.3f}" for c, v in cmap.items()]
        print(f"  {key:28s}: " + " | ".join(parts))

    print("\n=== SYNTHETIC_SENSITIVITY_CHECK (locked sid=4 opp_unique_d8, bal2_i8) ===")
    for nm, cmap in drift_sens.items():
        print(f"  [{nm}]")
        for cand, smap in cmap.items():
            parts = [f"{sn}={sv['bal2_i8']:.3f}" for sn, sv in smap.items()]
            print(f"    {cand:14s}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
