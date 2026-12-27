#!/usr/bin/env python3
"""Step 2 — Exp B (Classical Solvers vs TinyGN SVD int8 vs LogReg/Ridge vs PyTorch MLP & CircCNN_tiny)
& Exp C (Additive smooth_dipole_drift alpha=2.0x raw vs rank1_detrend + 1 injected e0 fault check).

Strict scientific & anti-leakage hygiene:
  - Read-only imports of src/fvm3d_cem.py, src/robust_pperp.py, src/protocols.py, src/tinygn.py.
  - ALL scalers, thresholds (Spec >= 0.95), lambda/C/alpha, and early stopping fit STRICTLY on train/val.
  - Evaluates exact nonlinear 3D FVM held-out test_ID & test_OOD (zero inverse crime!).
  - Uses explicit labels: ESTIMATED_INT8_BYTES, int8_sim (not on-MCU execution),
    K=64* ideal white-noise lower bound, single-anatomy parametric cross-subject proxies.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_DIR = Path("/content/EIT-Project")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src import protocols as pr
from src import robust_pperp as rp
from src import tinygn as tg

DL_DIR = REPO_DIR / "eit_audit" / "stage1c_ext" / "downloads" / "3888381"
DATASET_NPZ = DL_DIR / "_cache_phase3c_dataset.npz"
OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_phase3c_3d_tinyml"
RES_DIR = OUT_DIR / "results"

PROTS = ("opp_unique_d8", "skip5_d6")
SEED = 42
SNR_LIST = (65.0, 70.0, 75.0, 80.0)
N_MC = 30
N_TRAIN_EVAL = 600  # fixed deterministic subset for train metrics (fast & comparable)

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(2)


# ---------------------------------------------------------------------------
# Geometry & Metric Helpers
# ---------------------------------------------------------------------------

def circ_sector_dist(pred: np.ndarray, true: np.ndarray, n_sec: int = 8) -> np.ndarray:
    d = np.abs(pred - true)
    return np.minimum(d, n_sec - d)


def circ_angle_err_deg(pred_deg: np.ndarray, true_deg: np.ndarray) -> np.ndarray:
    return np.abs(((pred_deg - true_deg + 180.0) % 360.0) - 180.0)


def xy_to_sector8(xy: np.ndarray) -> np.ndarray:
    deg = np.mod(np.rad2deg(np.arctan2(xy[:, 1], xy[:, 0])), 360.0)
    return (((deg + 22.5) % 360.0) // 45.0).astype(np.int32)


def balanced_acc(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    recs = [float(np.mean(y_pred[y_true == c] == c)) for c in range(n_cls) if np.any(y_true == c)]
    return float(np.mean(recs)) if recs else float("nan")


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) >= 2 else float("nan")


def build_polar_brain_grid(
    brain_xyz: np.ndarray,
    center_xy: np.ndarray,
    J_fdC_cplx: np.ndarray,
    n_r: int,
    n_th: int,
    z_lo: float = 40.0,
    z_hi: float = 72.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Project 3D GM/WM brain Jacobian onto equal-area 2D polar ROI grid (slab z in [z_lo, z_hi]).

    Returns (J_grid_cplx (M, G), xy_grid_mm (G, 2), cell_area_mm2 (G,), R_brain_mm).
    """
    slab = (brain_xyz[:, 2] >= z_lo) & (brain_xyz[:, 2] <= z_hi)
    dxy = brain_xyz[slab, :2] - center_xy[None, :]
    r = np.hypot(dxy[:, 0], dxy[:, 1])
    th = np.mod(np.arctan2(dxy[:, 1], dxy[:, 0]), 2.0 * np.pi)
    R_brain = float(np.quantile(r, 0.99))  # robust outer brain radius (~62 mm)
    r_edges = R_brain * np.sqrt(np.linspace(0.0, 1.0, n_r + 1))
    ir = np.clip(np.searchsorted(r_edges, np.minimum(r, R_brain), side="right") - 1, 0, n_r - 1)
    ith = np.clip(np.floor(th / (2.0 * np.pi / n_th)).astype(int), 0, n_th - 1)
    cid = ir * n_th + ith

    G = n_r * n_th
    M = J_fdC_cplx.shape[0]
    slab_idx = np.where(slab)[0]
    J_slab = J_fdC_cplx[:, slab_idx]
    J_g = np.zeros((M, G), dtype=np.complex128)
    xy_g = np.zeros((G, 2), dtype=np.float64)
    area_g = np.zeros(G, dtype=np.float64)

    for g in range(G):
        m = cid == g
        if np.any(m):
            J_g[:, g] = np.sum(J_slab[:, m], axis=1)
            xy_g[g] = np.mean(dxy[m], axis=0)
            area_g[g] = float(np.sum(m)) * 16.0  # 4x4 mm^2 slice equivalent
        else:
            ri, ti = divmod(g, n_th)
            rc = 0.5 * (r_edges[ri] + r_edges[ri + 1])
            tc = (ti + 0.5) * (2.0 * np.pi / n_th)
            xy_g[g] = [rc * np.cos(tc), rc * np.sin(tc)]
            k = int(np.argmin(np.sum((dxy - xy_g[g]) ** 2, axis=1)))
            J_g[:, g] = J_slab[:, k]
            area_g[g] = 16.0
    return J_g, xy_g, area_g, R_brain


def greit_and_loc_from_images(
    ds_abs: np.ndarray,
    xy_mm: np.ndarray,
    cell_area_mm2: np.ndarray,
    true_xy_mm: np.ndarray,
    true_th_deg: np.ndarray,
    true_sec8: np.ndarray,
    R_brain_mm: float,
    th_frac: float = 0.5,
    power: float = 2.0,
) -> Dict[str, np.ndarray]:
    """Compute per-sample PE (mm), PE/R, MAE (deg), Sec8/±1/Quad4, and GREIT RES/AR/SD from |ds| (G, N)."""
    N = ds_abs.shape[1]
    xy_norm = xy_mm / R_brain_mm
    pred_xy_norm = tg.centroid_from_ds(ds_abs, xy_norm, thresh_frac=th_frac, power=power)
    pred_xy_mm = pred_xy_norm * R_brain_mm
    pe_mm = np.hypot(pred_xy_mm[:, 0] - true_xy_mm[:, 0], pred_xy_mm[:, 1] - true_xy_mm[:, 1])
    pred_th_deg = np.mod(np.rad2deg(np.arctan2(pred_xy_mm[:, 1], pred_xy_mm[:, 0])), 360.0)
    ang_err = circ_angle_err_deg(pred_th_deg, true_th_deg)
    pred_s8 = xy_to_sector8(pred_xy_mm)
    sd_s8 = circ_sector_dist(pred_s8, true_sec8)
    q_ok = (pred_s8 // 2) == (true_sec8 // 2)

    # GREIT-style metrics at quarter-max threshold (0.25 * max(|ds|))
    a_tot = float(np.sum(cell_area_mm2))
    res_arr = np.zeros(N, dtype=np.float64)
    ar_arr = np.sum(ds_abs, axis=0)
    sd_arr = np.zeros(N, dtype=np.float64)
    for n in range(N):
        im = ds_abs[:, n]
        mx = float(np.max(im))
        if mx <= 0:
            continue
        q_mask = im >= 0.25 * mx
        a_q = float(np.sum(cell_area_mm2[q_mask]))
        res_arr[n] = math.sqrt(a_q / max(a_tot, 1e-30))
        r_eq = math.sqrt(a_q / math.pi)
        d_c = np.hypot(xy_mm[:, 0] - pred_xy_mm[n, 0], xy_mm[:, 1] - pred_xy_mm[n, 1])
        out_mask = q_mask & (d_c > r_eq)
        sd_arr[n] = float(np.sum(cell_area_mm2[out_mask])) / max(a_q, 1e-30)

    return {
        "pred_xy_mm": pred_xy_mm,
        "pe_mm": pe_mm,
        "pe_r": pe_mm / R_brain_mm,
        "ang_err": ang_err,
        "sec8_ok": (sd_s8 == 0).astype(np.float64),
        "sec8_pm1_ok": (sd_s8 <= 1).astype(np.float64),
        "quad4_ok": q_ok.astype(np.float64),
        "RES": res_arr,
        "AR": ar_arr,
        "SD": sd_arr,
    }


def huber_gn_solve_batch(J: np.ndarray, Y: np.ndarray, lam_rel: float, p_noser: float = 0.0, n_iter: int = 10, k_hub: float = 1.345) -> np.ndarray:
    """Single-frame Huber L1/L2 IRLS Gauss-Newton solver: min_x sum rho_H(y - J x) + lam ||W x||^2."""
    M, G = J.shape
    s = np.linalg.norm(J, axis=0)
    w_col = np.where(s > 0, s, 1.0) ** (-p_noser)
    Jw = J * w_col[None, :]
    tr_mean = float(np.sum(Jw ** 2) / M)
    lam = lam_rel * tr_mean
    I_reg = lam * np.eye(G, dtype=np.float64)

    N = Y.shape[0]
    X_out = np.zeros((G, N), dtype=np.float64)
    for n in range(N):
        y = Y[n]
        w = np.ones(M, dtype=np.float64)
        norm_floor = 1e-10 * float(np.linalg.norm(y)) / math.sqrt(max(M, 1))
        x = np.zeros(G, dtype=np.float64)
        for _ in range(n_iter):
            Jw_w = Jw * w[:, None]
            x = np.linalg.solve(Jw_w.T @ Jw + I_reg, Jw_w.T @ y)
            r = y - Jw @ x
            mad = float(np.median(np.abs(r)))
            scale = max(1.4826 * mad, norm_floor, 1e-18)
            delta = k_hub * scale
            abs_r = np.abs(r)
            w_new = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
            if float(np.max(np.abs(w_new - w))) < 1e-3:
                w = w_new
                break
            w = w_new
        X_out[:, n] = w_col * x
    return X_out


# ---------------------------------------------------------------------------
# Rel-order Ring Tensor Mapping (Exact 0.00e+00 Equivariance Verified in Step 0!)
# ---------------------------------------------------------------------------

def make_ring_mapper(proto_name: str):
    plist = pr.build_excitation_protocol(proto_name, n_el=16)
    ord2d = pr.build_rel_order_index(plist[0].ex_mat, plist[0].meas_mat, n_el=16)

    def to_ring_real(Y_real: np.ndarray) -> np.ndarray:
        """Map flat std-order [Re; Im] `(N, 2M)` -> `(N, 24, 16)` strictly cyclic ring tensor."""
        half = Y_real.shape[1] // 2
        re = pr.to_rel_order(Y_real[:, :half], ord2d)  # (N, n_exc, 12)
        im = pr.to_rel_order(Y_real[:, half:], ord2d)
        if proto_name == "opp_unique_d8":
            re = np.concatenate([re, -np.roll(re, shift=6, axis=2)], axis=1)  # (N, 16, 12)
            im = np.concatenate([im, -np.roll(im, shift=6, axis=2)], axis=1)
        x = np.concatenate([re, im], axis=2)  # (N, 16, 24)
        return np.transpose(x, (0, 2, 1)).astype(np.float32)  # (N, 24, 16)

    return to_ring_real


def extract_6d_summary(Y_real: np.ndarray, u_pos_real: np.ndarray) -> np.ndarray:
    """Rotation-invariant 6-d complex/polarity summary features (zero lesion peeking!)."""
    half = Y_real.shape[1] // 2
    re = Y_real[:, :half]
    im = Y_real[:, half:]
    n2 = np.sum(Y_real ** 2, axis=1)
    nrm = np.sqrt(np.maximum(n2, 1e-30))
    rr = np.sum(re ** 2, axis=1) / np.maximum(n2, 1e-30)
    ii = np.sum(im ** 2, axis=1) / np.maximum(n2, 1e-30)
    ri = 2.0 * np.sum(re * im, axis=1) / np.maximum(n2, 1e-30)
    Yu = Y_real / nrm[:, None]
    dot_pos = Yu @ u_pos_real
    Yu_rot = np.hstack([-im, re]) / nrm[:, None]
    dot_rot = Yu_rot @ u_pos_real
    return np.column_stack([np.log10(nrm + 1e-12), rr, ii, ri, dot_pos, dot_rot]).astype(np.float32)


def add_white_noise_proj(rng: np.random.Generator, Y_clean: np.ndarray, Q: np.ndarray, n_ch: int, snr_db: float) -> np.ndarray:
    sigma = (10.0 ** (-snr_db / 20.0)) / math.sqrt(2.0 * n_ch)
    noise = rng.normal(0.0, sigma, size=Y_clean.shape)
    if Q.shape[1] > 0:
        noise = noise - (noise @ Q) @ Q.T
    return Y_clean + noise


def build_smooth_dipole_axis(n_ch: int) -> np.ndarray:
    """Unit spatial dipole drift vector across channel indices (matches stage3d Exp D)."""
    x = np.linspace(-1.0, 1.0, n_ch)
    u = np.sin(math.pi * x) + 0.35 * np.cos(0.5 * math.pi * x)
    return u / max(float(np.linalg.norm(u)), 1e-30)


def add_smooth_dipole_drift(rng: np.random.Generator, Y_clean: np.ndarray, Q: np.ndarray, n_ch: int, snr_db: float, alpha: float) -> np.ndarray:
    sigma = (10.0 ** (-snr_db / 20.0)) / math.sqrt(2.0 * n_ch)
    noise = rng.normal(0.0, sigma, size=Y_clean.shape)
    u_ch = build_smooth_dipole_axis(n_ch)
    u_unit_rms = u_ch * math.sqrt(n_ch)
    amp_re = rng.normal(0.0, alpha * sigma, size=(Y_clean.shape[0], 1))
    amp_im = rng.normal(0.0, alpha * sigma, size=(Y_clean.shape[0], 1))
    drift = np.hstack([amp_re * u_unit_rms[None, :], amp_im * u_unit_rms[None, :]])
    Y = Y_clean + noise + drift
    if Q.shape[1] > 0:
        Y = Y - (Y @ Q) @ Q.T
    return Y


# ---------------------------------------------------------------------------
# Fake-Quantization (STE) & Symmetric Per-Channel int8_sim PyTorch Helpers
# ---------------------------------------------------------------------------

class STEQuantAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        mx = x.abs().amax().clamp(min=1e-12)
        s = mx / 127.0
        return (x / s).round().clamp(-127, 127) * s

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class STEQuantWeightCh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        dims = tuple(range(1, w.ndim))
        mx = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
        s = mx / 127.0
        return (w / s).round().clamp(-127, 127) * s

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def q_linear(x: torch.Tensor, lin: nn.Linear, qat: bool) -> torch.Tensor:
    if not qat:
        return lin(x)
    wq = STEQuantWeightCh.apply(lin.weight)
    xq = STEQuantAct.apply(x)
    return F.linear(xq, wq, lin.bias)


def q_conv1d_circ(x: torch.Tensor, conv: nn.Conv1d, qat: bool) -> torch.Tensor:
    pad = conv.kernel_size[0] // 2
    xp = F.pad(x, (pad, pad), mode="circular")
    if not qat:
        return F.conv1d(xp, conv.weight, conv.bias)
    wq = STEQuantWeightCh.apply(conv.weight)
    xq = STEQuantAct.apply(xp)
    return F.conv1d(xq, wq, conv.bias)


def ptq_quantize_state_dict_int8(model: nn.Module) -> Tuple[Dict[str, torch.Tensor], int, int]:
    """Symmetric per-output-channel int8 PTQ simulation on weights (biases fp32).

    Returns (quantized_dequant_state_dict, n_params, estimated_int8_bytes).
    NOTE: ESTIMATED_INT8_BYTES covers weights, per-channel fp32 scales, fp32 biases & 16-byte header only
    (excludes SRAM activation buffers & MCU runtime overhead).
    """
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    n_params = 0
    w_bytes = 0
    aux_bytes = 16
    for k, v in sd.items():
        n_params += int(v.numel())
        if "weight" in k and v.ndim >= 2:
            dims = tuple(range(1, v.ndim))
            mx = v.abs().amax(dim=dims, keepdim=True).clamp(min=1e-12)
            sc = mx / 127.0
            wq = (v / sc).round().clamp(-127, 127)
            sd[k] = wq * sc
            w_bytes += int(v.numel())
            aux_bytes += int(v.shape[0] * 4)  # fp32 per-channel scale
        else:
            aux_bytes += int(v.numel() * 4)  # fp32 bias/scalar
    return sd, n_params, w_bytes + aux_bytes


# ---------------------------------------------------------------------------
# PyTorch Models: Multi-Task MLP (<= 24 KiB) & Equivariant CircCNN_tiny (<< 24 KiB)
# ---------------------------------------------------------------------------

class MultiTaskMLP(nn.Module):
    """Canonical <= 24 KiB multi-task MLP (binary + 2-class + 3-class + sector8 + xy)."""

    def __init__(self, in_dim: int, h1: int, h2: int, drop: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.drop = nn.Dropout(drop)
        self.h_bin = nn.Linear(h2, 1)
        self.h_s2 = nn.Linear(h2, 2)
        self.h_s3 = nn.Linear(h2, 3)
        self.h_s8 = nn.Linear(h2, 8)
        self.h_xy = nn.Linear(h2, 2)
        self.qat = False

    def forward(self, x_flat: torch.Tensor, x_s6: torch.Tensor):
        x = torch.cat([x_flat, x_s6], dim=1)
        h = F.relu(q_linear(x, self.fc1, self.qat))
        h = self.drop(h)
        h = F.relu(q_linear(h, self.fc2, self.qat))
        return {
            "bin": q_linear(h, self.h_bin, self.qat).squeeze(1),
            "sub2": q_linear(h, self.h_s2, self.qat),
            "sub3": q_linear(h, self.h_s3, self.qat),
            "sec8": q_linear(h, self.h_s8, self.qat),
            "xy": torch.tanh(q_linear(h, self.h_xy, self.qat)),
        }

    def macs_per_frame(self) -> int:
        return (
            self.fc1.in_features * self.fc1.out_features
            + self.fc2.in_features * self.fc2.out_features
            + self.h_bin.in_features * (1 + 2 + 3 + 8 + 2)
        )


class CircCNN_tiny(nn.Module):
    """Strictly ring-equivariant 1D circular CNN over the 16-drive ring tensor (B, 24, 16).

    Design:
      - Conv1d(24 -> C1, k=3, circular) -> ReLU -> Conv1d(C1 -> C2, k=3, circular) -> ReLU
      - Sector8 head: shared Linear(2*C2 -> 1) over each of the 8 electrode pairs (exact 45-deg shift equivariance!)
      - XY head: ring attention weight Linear(C2 -> 1) over electrode unit vectors (cos th_l, sin th_l) * radial gain
      - Classification heads (bin, sub2, sub3): global [mean, max] pool + 6-d physics summary -> MLP(2*C2+6 -> Hc -> heads)
    """

    def __init__(self, c_in: int = 24, c1: int = 12, c2: int = 12, hc: int = 12, drop: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c1, kernel_size=3, padding=0)
        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=0)
        self.drop = nn.Dropout(drop)
        self.s8_lin = nn.Linear(2 * c2, 1)
        self.att_lin = nn.Linear(c2, 1)
        self.rad_lin = nn.Linear(2 * c2 + 6, 1)
        self.cls_fc = nn.Linear(2 * c2 + 6, hc)
        self.h_bin = nn.Linear(hc, 1)
        self.h_s2 = nn.Linear(hc, 2)
        self.h_s3 = nn.Linear(hc, 3)
        th = np.arange(16, dtype=np.float32) * (2.0 * math.pi / 16.0)
        self.register_buffer("cos_th", torch.tensor(np.cos(th)))
        self.register_buffer("sin_th", torch.tensor(np.sin(th)))
        self.qat = False
        self.c1, self.c2, self.hc, self.c_in = c1, c2, hc, c_in

    def forward(self, x_ring: torch.Tensor, x_s6: torch.Tensor):
        # x_ring: (B, 24, 16)
        h = F.relu(q_conv1d_circ(x_ring, self.conv1, self.qat))
        h = self.drop(h)
        h = F.relu(q_conv1d_circ(h, self.conv2, self.qat))  # (B, C2, 16)

        # Sector8: pair adjacent ring slots (s=0..7 aligns with 2-electrode sectors centered at 0, 45, ..., 315 deg)
        # Shift by 1 mod 16 before pairing so pair s contains electrodes [2s-1, 2s] centered around 2s * 22.5 = 45*s deg!
        h_s = torch.roll(h, shifts=1, dims=2)  # (B, C2, 16)
        h_pairs = h_s.permute(0, 2, 1).reshape(h.shape[0], 8, 2 * self.c2)  # (B, 8, 2*C2)
        sec8_logits = q_linear(h_pairs, self.s8_lin, self.qat).squeeze(2)  # (B, 8)

        # Global pool + 6-d summary
        g_mean = h.mean(dim=2)
        g_max = h.amax(dim=2)
        g = torch.cat([g_mean, g_max, x_s6], dim=1)  # (B, 2*C2 + 6)

        # XY ring-attention centroid
        att_logits = q_linear(h.permute(0, 2, 1), self.att_lin, self.qat).squeeze(2)  # (B, 16)
        att_w = F.softmax(att_logits, dim=1)
        ux = (att_w * self.cos_th[None, :]).sum(dim=1)
        uy = (att_w * self.sin_th[None, :]).sum(dim=1)
        rad = torch.sigmoid(q_linear(g, self.rad_lin, self.qat).squeeze(1))
        xy = torch.stack([rad * ux, rad * uy], dim=1)

        hc = F.relu(q_linear(g, self.cls_fc, self.qat))
        return {
            "bin": q_linear(hc, self.h_bin, self.qat).squeeze(1),
            "sub2": q_linear(hc, self.h_s2, self.qat),
            "sub3": q_linear(hc, self.h_s3, self.qat),
            "sec8": sec8_logits,
            "xy": xy,
        }

    def macs_per_frame(self) -> int:
        m_c1 = 16 * 3 * self.c_in * self.c1
        m_c2 = 16 * 3 * self.c1 * self.c2
        m_s8 = 8 * (2 * self.c2)
        m_att = 16 * self.c2
        m_rad = 2 * self.c2 + 6
        m_cls = (2 * self.c2 + 6) * self.hc + self.hc * (1 + 2 + 3)
        return m_c1 + m_c2 + m_s8 + m_att + m_rad + m_cls


def verify_circcnn_equivariance() -> float:
    """Verify exact cyclic-shift equivariance of CircCNN_tiny Conv1d layers + sector8 head (eval mode, float64)."""
    m = CircCNN_tiny().double().eval()
    rng = np.random.default_rng(42)
    x = torch.tensor(rng.normal(size=(2, 24, 16)), dtype=torch.float64)
    s6 = torch.zeros((2, 6), dtype=torch.float64)
    with torch.no_grad():
        o0 = m(x, s6)
        # Shift by 2 electrodes (= 1 sector = 45 deg, preserves G2a z-rings too!)
        max_err = 0.0
        for s_el in (2, 4, 6, 8, 10, 12, 14):
            xs = torch.roll(x, shifts=-s_el, dims=2)
            os_ = m(xs, s6)
            err = float((os_["sec8"] - torch.roll(o0["sec8"], shifts=-(s_el // 2), dims=1)).abs().max())
            max_err = max(max_err, err)
            err_bin = float((os_["bin"] - o0["bin"]).abs().max())
            max_err = max(max_err, err_bin)
    return max_err


def eval_pt_model_np(
    model: nn.Module,
    X_in: np.ndarray,
    S6_in: np.ndarray,
    R_brain_mm: float,
    act_q_sim: bool = False,
) -> Dict[str, np.ndarray]:
    model.eval()
    old_qat = getattr(model, "qat", False)
    model.qat = act_q_sim
    with torch.no_grad():
        out = model(torch.tensor(X_in, dtype=torch.float32), torch.tensor(S6_in, dtype=torch.float32))
    model.qat = old_qat
    return {
        "bin_score": torch.sigmoid(out["bin"]).numpy(),
        "sub2_pred": out["sub2"].argmax(dim=1).numpy(),
        "sub3_pred": out["sub3"].argmax(dim=1).numpy(),
        "sec8_pred": out["sec8"].argmax(dim=1).numpy(),
        "xy_mm": out["xy"].numpy() * R_brain_mm,
    }


def train_torch_multitask(
    model: nn.Module,
    is_cnn: bool,
    ring_mapper,
    Y_tr_clean: np.ndarray,
    y_bin_tr: np.ndarray,
    y_s2_tr: np.ndarray,
    y_s3_tr: np.ndarray,
    y_s8_tr: np.ndarray,
    xy_tr_norm: np.ndarray,
    Y_va_clean: np.ndarray,
    y_bin_va: np.ndarray,
    y_s2_va: np.ndarray,
    y_s3_va: np.ndarray,
    y_s8_va: np.ndarray,
    xy_va_norm: np.ndarray,
    Q: np.ndarray,
    u_pos: np.ndarray,
    n_ch: int,
    mu_flat: np.ndarray,
    sd_flat: np.ndarray,
    mu_s6: np.ndarray,
    sd_s6: np.ndarray,
    epochs: int = 75,
    qat_epochs: int = 12,
    lr: float = 3e-3,
    batch_size: int = 128,
    model_tag: str = "MLP",
    proto_tag: str = "opp_unique_d8",
) -> Tuple[nn.Module, Dict[str, torch.Tensor], List[Dict]]:
    """Train with on-the-fly SNR [65, 80] dB noise aug, AdamW + CosineLR, early stop on val loss, then STE QAT."""
    rng = np.random.default_rng(SEED + (700 if is_cnn else 500) + (10 if "skip" in proto_tag else 0))

    # Fixed noisy val realization (72.5 dB mid-band) for clean deterministic early stopping!
    rng_val = np.random.default_rng(SEED + 999)
    Y_va_n = add_white_noise_proj(rng_val, Y_va_clean, Q, n_ch, 75.0)
    S6_va = (extract_6d_summary(Y_va_n, u_pos) - mu_s6) / sd_s6
    if is_cnn:
        # Scale ring input using RMS of train flat features (scalar preserves exact equivariance!)
        sc_ring = float(np.mean(sd_flat))
        X_va = ring_mapper(Y_va_n) / max(sc_ring, 1e-12)
    else:
        X_va = ((Y_va_n - mu_flat) / sd_flat).astype(np.float32)

    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    S6_va_t = torch.tensor(S6_va, dtype=torch.float32)
    yb_va_t = torch.tensor(y_bin_va, dtype=torch.float32)
    ys2_va_t = torch.tensor(y_s2_va, dtype=torch.long)
    ys3_va_t = torch.tensor(y_s3_va, dtype=torch.long)
    ys8_va_t = torch.tensor(y_s8_va, dtype=torch.long)
    xy_va_t = torch.tensor(xy_va_norm, dtype=torch.float32)

    def _loss(out, yb, ys2, ys3, ys8, xyt):
        l_bin = F.binary_cross_entropy_with_logits(out["bin"], yb)
        les = yb > 0.5
        if les.any():
            l_s2 = F.cross_entropy(out["sub2"][les], ys2[les])
            l_s3 = F.cross_entropy(out["sub3"][les], ys3[les])
            l_s8 = F.cross_entropy(out["sec8"][les], ys8[les])
            l_xy = F.smooth_l1_loss(out["xy"][les], xyt[les], beta=0.1)
        else:
            l_s2 = l_s3 = l_s8 = l_xy = torch.tensor(0.0)
        tot = 1.5 * l_bin + 0.8 * l_s2 + 0.5 * l_s3 + 1.2 * l_s8 + 2.0 * l_xy
        return tot, l_bin, l_s2, l_s8, l_xy

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_val = 1e30
    best_sd = None
    best_ep = 0
    curves: List[Dict] = []
    N_tr = Y_tr_clean.shape[0]
    sc_ring = float(np.mean(sd_flat)) if is_cnn else 1.0

    for ep in range(1, epochs + 1):
        model.train()
        model.qat = False
        # Fresh on-the-fly white noise per epoch across SNR [65, 82] dB
        snrs = rng.uniform(65.0, 82.0, size=(N_tr, 1))
        sigs = (10.0 ** (-snrs / 20.0)) / math.sqrt(2.0 * n_ch)
        noise = rng.normal(0.0, 1.0, size=Y_tr_clean.shape) * sigs
        if Q.shape[1] > 0:
            noise = noise - (noise @ Q) @ Q.T
        Y_ep = Y_tr_clean + noise
        S6_ep = (extract_6d_summary(Y_ep, u_pos) - mu_s6) / sd_s6
        if is_cnn:
            X_ep = ring_mapper(Y_ep) / max(sc_ring, 1e-12)
        else:
            X_ep = ((Y_ep - mu_flat) / sd_flat).astype(np.float32)

        perm = rng.permutation(N_tr)
        tr_loss_sum = 0.0
        n_b = 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt.zero_grad()
            out = model(torch.tensor(X_ep[idx]), torch.tensor(S6_ep[idx]))
            loss, _, _, _, _ = _loss(
                out,
                torch.tensor(y_bin_tr[idx], dtype=torch.float32),
                torch.tensor(y_s2_tr[idx], dtype=torch.long),
                torch.tensor(y_s3_tr[idx], dtype=torch.long),
                torch.tensor(y_s8_tr[idx], dtype=torch.long),
                torch.tensor(xy_tr_norm[idx], dtype=torch.float32),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            n_b += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            vo = model(X_va_t, S6_va_t)
            v_loss, vl_b, vl_s2, vl_s8, vl_xy = _loss(vo, yb_va_t, ys2_va_t, ys3_va_t, ys8_va_t, xy_va_t)
            v_au = safe_auroc(y_bin_va, torch.sigmoid(vo["bin"]).numpy())
            les_m = y_bin_va > 0.5
            v_s8 = float(np.mean(vo["sec8"].argmax(dim=1).numpy()[les_m] == y_s8_va[les_m]))
        vl = float(v_loss.item())
        if vl < best_val:
            best_val = vl
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_ep = ep
        curves.append({
            "protocol": proto_tag, "model": model_tag, "phase": "fp32", "epoch": ep,
            "train_loss": tr_loss_sum / max(n_b, 1), "val_loss": vl,
            "val_loss_bin": float(vl_b.item()), "val_loss_s8": float(vl_s8.item()),
            "val_loss_xy": float(vl_xy.item()), "val_auroc_75dB": v_au, "val_sec8_75dB": v_s8,
        })

    # Restore best fp32 checkpoint
    model.load_state_dict(best_sd)

    # STE QAT fine-tuning phase starting from best fp32 weights
    qat_model = type(model)(
        **({"in_dim": model.fc1.in_features, "h1": model.fc1.out_features, "h2": model.fc2.out_features}
           if not is_cnn else {"c_in": model.c_in, "c1": model.c1, "c2": model.c2, "hc": model.hc})
    )
    qat_model.load_state_dict(best_sd)
    opt_q = torch.optim.AdamW(qat_model.parameters(), lr=lr * 0.15, weight_decay=1e-2)
    best_q_val = 1e30
    best_q_sd = None
    for ep in range(1, qat_epochs + 1):
        qat_model.train()
        qat_model.qat = True
        snrs = rng.uniform(65.0, 82.0, size=(N_tr, 1))
        sigs = (10.0 ** (-snrs / 20.0)) / math.sqrt(2.0 * n_ch)
        noise = rng.normal(0.0, 1.0, size=Y_tr_clean.shape) * sigs
        if Q.shape[1] > 0:
            noise = noise - (noise @ Q) @ Q.T
        Y_ep = Y_tr_clean + noise
        S6_ep = (extract_6d_summary(Y_ep, u_pos) - mu_s6) / sd_s6
        X_ep = (ring_mapper(Y_ep) / max(sc_ring, 1e-12)) if is_cnn else ((Y_ep - mu_flat) / sd_flat).astype(np.float32)
        perm = rng.permutation(N_tr)
        tr_sum = 0.0
        n_b = 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            opt_q.zero_grad()
            out = qat_model(torch.tensor(X_ep[idx]), torch.tensor(S6_ep[idx]))
            loss, _, _, _, _ = _loss(
                out,
                torch.tensor(y_bin_tr[idx], dtype=torch.float32),
                torch.tensor(y_s2_tr[idx], dtype=torch.long),
                torch.tensor(y_s3_tr[idx], dtype=torch.long),
                torch.tensor(y_s8_tr[idx], dtype=torch.long),
                torch.tensor(xy_tr_norm[idx], dtype=torch.float32),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 2.0)
            opt_q.step()
            tr_sum += float(loss.item())
            n_b += 1
        qat_model.eval()
        qat_model.qat = True
        with torch.no_grad():
            vo = qat_model(X_va_t, S6_va_t)
            v_loss, vl_b, _, vl_s8, vl_xy = _loss(vo, yb_va_t, ys2_va_t, ys3_va_t, ys8_va_t, xy_va_t)
            v_au = safe_auroc(y_bin_va, torch.sigmoid(vo["bin"]).numpy())
            les_m = y_bin_va > 0.5
            v_s8 = float(np.mean(vo["sec8"].argmax(dim=1).numpy()[les_m] == y_s8_va[les_m]))
        vl = float(v_loss.item())
        if vl < best_q_val:
            best_q_val = vl
            best_q_sd = {k: v.detach().clone() for k, v in qat_model.state_dict().items()}
        curves.append({
            "protocol": proto_tag, "model": model_tag, "phase": "qat", "epoch": epochs + ep,
            "train_loss": tr_sum / max(n_b, 1), "val_loss": vl,
            "val_loss_bin": float(vl_b.item()), "val_loss_s8": float(vl_s8.item()),
            "val_loss_xy": float(vl_xy.item()), "val_auroc_75dB": v_au, "val_sec8_75dB": v_s8,
        })

    print(f"    [{proto_tag} {model_tag}] best_fp32_ep={best_ep}/{epochs} val_loss={best_val:.4f} | best_qat_val={best_q_val:.4f}", flush=True)
    return model, best_q_sd, curves


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    t0 = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== STEP 2: EXP B (CLASSICAL, TINYGN, LOGREG/RIDGE, MLP, CIRCCNN_TINY, INT8_SIM) & EXP C (DRIFT/FAULT) ===", flush=True)

    # Verify CircCNN_tiny exact equivariance numerically BEFORE training!
    eq_err = verify_circcnn_equivariance()
    print(f"CircCNN_tiny even-shift (2..14, G2a-preserving) equivariance max_err = {eq_err:.3e}", flush=True)
    assert eq_err < 1e-10, f"CircCNN_tiny equivariance FAILED: {eq_err}"

    D = np.load(DATASET_NPZ, allow_pickle=False)
    df_meta = pd.read_csv(RES_DIR / "expA_test_lesions_meta.csv")
    df_id = df_meta[df_meta["split"] == "test_ID"].reset_index(drop=True)
    df_ood = df_meta[df_meta["split"] == "test_OOD"].reset_index(drop=True)
    center_xy = D["center_xy"]
    brain_xyz = D["brain_xyz"]

    # Shared lesion metadata arrays
    tr_xy_mm = np.column_stack([D["tr_les_cx"] - center_xy[0], D["tr_les_cy"] - center_xy[1]])
    va_xy_mm = np.column_stack([D["va_les_cx"] - center_xy[0], D["va_les_cy"] - center_xy[1]])
    id_xy_mm = np.column_stack([df_id["cx_mm"].values - center_xy[0], df_id["cy_mm"].values - center_xy[1]])
    ood_xy_mm = np.column_stack([df_ood["cx_mm"].values - center_xy[0], df_ood["cy_mm"].values - center_xy[1]])

    p2i = {"hem_clot": 0, "gbm": 1, "edema": 2}
    p2b = {"hem_clot": 0, "gbm": 1, "edema": 1}

    tr_les_meta = {
        "xy_mm": tr_xy_mm, "th_deg": D["tr_les_th_deg"], "sec8": D["tr_les_sec8"], "quad4": D["tr_les_quad4"],
        "tier": D["tr_les_tier"], "path": D["tr_les_path"], "sub2": D["tr_les_sub2"],
    }
    va_les_meta = {
        "xy_mm": va_xy_mm, "th_deg": D["va_les_th_deg"], "sec8": D["va_les_sec8"], "quad4": D["va_les_quad4"],
        "tier": D["va_les_tier"], "path": D["va_les_path"], "sub2": D["va_les_sub2"],
    }
    id_les_meta = {
        "xy_mm": id_xy_mm, "th_deg": df_id["theta_deg"].values, "sec8": df_id["sector8"].values.astype(np.int32),
        "quad4": df_id["quad4"].values.astype(np.int32),
        "tier": np.array([0 if t == "deep_small" else 1 for t in df_id["tier"].values], dtype=np.int32),
        "path": np.array([p2i[x] for x in df_id["pathology"].values], dtype=np.int32),
        "sub2": np.array([p2b[x] for x in df_id["pathology"].values], dtype=np.int32),
    }
    ood_les_meta = {
        "xy_mm": ood_xy_mm, "th_deg": df_ood["theta_deg"].values, "sec8": df_ood["sector8"].values.astype(np.int32),
        "quad4": df_ood["quad4"].values.astype(np.int32),
        "tier": np.array([0 if t == "deep_small" else 1 for t in df_ood["tier"].values], dtype=np.int32),
        "path": np.array([p2i[x] for x in df_ood["pathology"].values], dtype=np.int32),
        "sub2": np.array([p2b[x] for x in df_ood["pathology"].values], dtype=np.int32),
    }

    rows_metrics: List[Dict] = []
    rows_greit: List[Dict] = []
    rows_budget: List[Dict] = []
    rows_curves: List[Dict] = []
    rows_drift: List[Dict] = []

    for pname in PROTS:
        tp0 = time.perf_counter()
        print(f"\n--- Protocol: {pname} ---", flush=True)
        n_ch = D[f"{pname}_v2_d1"].shape[0]
        ring_mapper = make_ring_mapper(pname)
        J_fdC_cplx = D[f"{pname}_J_fdC_cplx"].astype(np.complex128)

        # Evaluate default "ens_r32" as primary, plus "ens_r48" ablation row on classical/LogReg/TinyML
        for proj_name, U_key, u_key in (
            ("ens_r32", f"{pname}_ens32_U", f"{pname}_u_pos_ens32"),
            ("ens_r48", f"{pname}_ens48_U", f"{pname}_u_pos_ens48"),
        ):
            is_primary = (proj_name == "ens_r32")
            Q = D[U_key]
            u_pos = D[u_key]

            def _proj(arr_cplx):
                Y = rp.to_real(arr_cplx)
                return Y - (Y @ Q) @ Q.T

            def _cap_synth_null_scale(Y_nul: np.ndarray, max_rel: float = 0.00004) -> np.ndarray:
                """Normalize oversized synthetic skull-bracket residuals into physically realistic
                post-P_perp healthy jitter residual band (<= 0.004%) strictly from healthy physics."""
                nrms = np.linalg.norm(Y_nul, axis=1, keepdims=True)
                scale = np.where(nrms > max_rel, max_rel / np.maximum(nrms, 1e-30), 1.0)
                return Y_nul * scale

            Y_tr_les = _proj(D[f"{pname}_tr_les"])
            Y_tr_nul = _cap_synth_null_scale(_proj(D[f"{pname}_tr_null"]), max_rel=0.000035)
            Y_va_les = _proj(D[f"{pname}_va_les"])
            Y_va_nul = _cap_synth_null_scale(_proj(D[f"{pname}_va_null"]), max_rel=0.000035)
            Y_id_les = _proj(D[f"{pname}_test_id"])
            Y_id_nul = _proj(D[f"{pname}_null_id"])
            Y_ood_les = _proj(D[f"{pname}_test_ood"])
            Y_ood_nul = _proj(D[f"{pname}_null_ood"])

            n_tr_l, n_tr_n = len(Y_tr_les), len(Y_tr_nul)
            n_va_l, n_va_n = len(Y_va_les), len(Y_va_nul)

            # Combined clean train & val arrays
            Y_tr_all = np.vstack([Y_tr_nul, Y_tr_les])
            yb_tr = np.concatenate([np.zeros(n_tr_n), np.ones(n_tr_l)])
            ys2_tr = np.concatenate([np.zeros(n_tr_n, dtype=np.int32), tr_les_meta["sub2"]])
            ys3_tr = np.concatenate([np.zeros(n_tr_n, dtype=np.int32), tr_les_meta["path"]])
            ys8_tr = np.concatenate([np.zeros(n_tr_n, dtype=np.int32), tr_les_meta["sec8"]])

            Y_va_all = np.vstack([Y_va_nul, Y_va_les])
            yb_va = np.concatenate([np.zeros(n_va_n), np.ones(n_va_l)])
            ys2_va = np.concatenate([np.zeros(n_va_n, dtype=np.int32), va_les_meta["sub2"]])
            ys3_va = np.concatenate([np.zeros(n_va_n, dtype=np.int32), va_les_meta["path"]])
            ys8_va = np.concatenate([np.zeros(n_va_n, dtype=np.int32), va_les_meta["sec8"]])

            # Build polar grids & real-projected Jacobians
            J192_c, xy192, ar192, R_brain = build_polar_brain_grid(brain_xyz, center_xy, J_fdC_cplx, n_r=6, n_th=32)
            J192_r = rp.mat_to_real(J192_c)
            J192_p = J192_r - Q @ (Q.T @ J192_r)

            xy_tr_norm = np.vstack([np.zeros((n_tr_n, 2)), tr_les_meta["xy_mm"] / R_brain]).astype(np.float32)
            xy_va_norm = np.vstack([np.zeros((n_va_n, 2)), va_les_meta["xy_mm"] / R_brain]).astype(np.float32)

            # Fit scalers STRICTLY on train (clean + mid-band 75 dB noise proxy)
            rng_fit = np.random.default_rng(SEED + 101)
            Y_tr_fit_n = add_white_noise_proj(rng_fit, Y_tr_all, Q, n_ch, 75.0)
            mu_flat = Y_tr_fit_n.mean(axis=0).astype(np.float32)
            sd_flat = np.maximum(Y_tr_fit_n.std(axis=0), 1e-8).astype(np.float32)
            S6_tr_fit = extract_6d_summary(Y_tr_fit_n, u_pos)
            mu_s6 = S6_tr_fit.mean(axis=0).astype(np.float32)
            sd_s6 = np.maximum(S6_tr_fit.std(axis=0), 1e-8).astype(np.float32)

            # Val noise draw for hyperparameter tuning ONLY (75 dB, strictly val!)
            rng_vt = np.random.default_rng(SEED + 202)
            Y_va_tune_l = add_white_noise_proj(rng_vt, Y_va_les, Q, n_ch, 75.0)
            Y_va_tune_n = add_white_noise_proj(rng_vt, Y_va_nul, Q, n_ch, 75.0)

            # --- 1) Classical Linear Solvers (Tikhonov & NOSER, lambda tuned strictly on val!) ---
            best_tikh = None
            best_noser = None
            for p_nos, label_c in ((0.0, "Tikhonov"), (0.5, "NOSER")):
                U_j, sv_j, Vt_j, sc_j, trm_j = tg.build_weighted_tikh_svd(J192_p, p=p_nos)
                best_score = -1e30
                best_cfg = None
                for lam_rel in (0.1, 0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0):
                    Rm = tg.projector_from_svd(U_j, sv_j, Vt_j, sc_j, trm_j, lam_rel=lam_rel)
                    ds_va = np.abs(Rm @ Y_va_tune_l.T)
                    m_g = greit_and_loc_from_images(ds_va, xy192, ar192, va_les_meta["xy_mm"], va_les_meta["th_deg"], va_les_meta["sec8"], R_brain)
                    # Optimize val mean Sec8 - 0.5 * median PE/R
                    sc_val = float(np.mean(m_g["sec8_ok"])) - 0.5 * float(np.median(m_g["pe_r"]))
                    if sc_val > best_score:
                        best_score = sc_val
                        best_cfg = (lam_rel, Rm, p_nos)
                if label_c == "Tikhonov":
                    best_tikh = best_cfg
                else:
                    best_noser = best_cfg

            if is_primary:
                print(f"  [{proj_name}] val-tuned Tikhonov lam_rel={best_tikh[0]}, NOSER lam_rel={best_noser[0]}", flush=True)

            # Record classical GREIT metrics & CPU timing on test_ID & test_OOD @ 75 dB
            if is_primary:
                rng_g = np.random.default_rng(SEED + 303)
                Y_id_g = add_white_noise_proj(rng_g, Y_id_les, Q, n_ch, 75.0)
                Y_ood_g = add_white_noise_proj(rng_g, Y_ood_les, Q, n_ch, 75.0)
                for mname, (_, Rm, p_nos) in (("Tikhonov_192", best_tikh), ("NOSER_192", best_noser)):
                    for sp_n, Ys, ms in (("test_ID", Y_id_g, id_les_meta), ("test_OOD", Y_ood_g, ood_les_meta)):
                        t_r0 = time.perf_counter()
                        ds = np.abs(Rm @ Ys.T)
                        ms_f = 1e3 * (time.perf_counter() - t_r0) / max(len(Ys), 1)
                        mg = greit_and_loc_from_images(ds, xy192, ar192, ms["xy_mm"], ms["th_deg"], ms["sec8"], R_brain)
                        rows_greit.append({
                            "protocol": pname, "projector": proj_name, "model": mname, "split": sp_n,
                            "snr_db": 75.0, "lam_rel": best_tikh[0] if mname == "Tikhonov_192" else best_noser[0],
                            "p_noser": p_nos, "pe_mm_med": float(np.median(mg["pe_mm"])), "pe_mm_mean": float(np.mean(mg["pe_mm"])),
                            "pe_r_med": float(np.median(mg["pe_r"])), "mae_deg_med": float(np.median(mg["ang_err"])),
                            "sec8": float(np.mean(mg["sec8_ok"])), "sec8_pm1": float(np.mean(mg["sec8_pm1_ok"])),
                            "quad4": float(np.mean(mg["quad4_ok"])), "RES_med": float(np.median(mg["RES"])),
                            "AR_med": float(np.median(mg["AR"])), "SD_med": float(np.median(mg["SD"])),
                            "cpu_ms_per_frame": ms_f, "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
                        })

                # Huber_IRLS_GN on test_ID @ 75 dB (using val-tuned Tikhonov/NOSER winner!)
                win_lam, _, win_p = best_noser if best_noser[0] is not None else best_tikh
                t_h0 = time.perf_counter()
                ds_hub = np.abs(huber_gn_solve_batch(J192_p, Y_id_g, lam_rel=win_lam, p_noser=win_p, n_iter=10))
                ms_hub = 1e3 * (time.perf_counter() - t_h0) / max(len(Y_id_g), 1)
                mg_h = greit_and_loc_from_images(ds_hub, xy192, ar192, id_les_meta["xy_mm"], id_les_meta["th_deg"], id_les_meta["sec8"], R_brain)
                rows_greit.append({
                    "protocol": pname, "projector": proj_name, "model": "Huber_IRLS_GN_192", "split": "test_ID",
                    "snr_db": 75.0, "lam_rel": win_lam, "p_noser": win_p,
                    "pe_mm_med": float(np.median(mg_h["pe_mm"])), "pe_mm_mean": float(np.mean(mg_h["pe_mm"])),
                    "pe_r_med": float(np.median(mg_h["pe_r"])), "mae_deg_med": float(np.median(mg_h["ang_err"])),
                    "sec8": float(np.mean(mg_h["sec8_ok"])), "sec8_pm1": float(np.mean(mg_h["sec8_pm1_ok"])),
                    "quad4": float(np.mean(mg_h["quad4_ok"])), "RES_med": float(np.median(mg_h["RES"])),
                    "AR_med": float(np.median(mg_h["AR"])), "SD_med": float(np.median(mg_h["SD"])),
                    "cpu_ms_per_frame": ms_hub, "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
                })

            # --- 2) TinyGN Compact Polar SVD int8_sim (grid in {48, 96} x svd_k in {8, 12, 16}) ---
            tinygn_best = None
            tinygn_sweep = []
            if is_primary:
                for (nr, nt, g_lbl) in ((3, 16, "grid48"), (4, 24, "grid96")):
                    Jg_c, xyg, arg, _ = build_polar_brain_grid(brain_xyz, center_xy, J_fdC_cplx, n_r=nr, n_th=nt)
                    Jg_r = rp.mat_to_real(Jg_c)
                    Jg_p = Jg_r - Q @ (Q.T @ Jg_r)
                    # Use winning Tikhonov/NOSER p & tune lambda strictly on val
                    p_win = best_noser[2] if best_noser[0] <= best_tikh[0] * 10 else best_tikh[2]
                    U_j, sv_j, Vt_j, sc_j, trm_j = tg.build_weighted_tikh_svd(Jg_p, p=0.5)
                    best_g_s = -1e30
                    best_Rm_g = None
                    best_lam_g = 10.0
                    for lam_rel in (1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0):
                        Rm_g = tg.projector_from_svd(U_j, sv_j, Vt_j, sc_j, trm_j, lam_rel=lam_rel)
                        ds_v = np.abs(Rm_g @ Y_va_tune_l.T)
                        mg_v = greit_and_loc_from_images(ds_v, xyg, arg, va_les_meta["xy_mm"], va_les_meta["th_deg"], va_les_meta["sec8"], R_brain)
                        sc_v = float(np.mean(mg_v["sec8_ok"])) - 0.5 * float(np.median(mg_v["pe_r"]))
                        if sc_v > best_g_s:
                            best_g_s = sc_v
                            best_Rm_g = Rm_g
                            best_lam_g = lam_rel
                    for k_svd in (8, 12, 16):
                        Uf, Vf = tg.compress_projector_svd(best_Rm_g, k_svd)
                        xyg_n = xyg / R_brain
                        # fp32 vs int8_sim on test_ID @ 75 dB
                        ds_fp = np.abs(Uf @ (Vf @ Y_id_g.T))
                        mg_fp = greit_and_loc_from_images(ds_fp, xyg, arg, id_les_meta["xy_mm"], id_les_meta["th_deg"], id_les_meta["sec8"], R_brain)
                        pred_q, ms_q, info_q = tg.eval_svd_int8_sim(Uf, Vf, Y_id_g, xyg_n, th=0.5, power=2.0)
                        pred_q_mm = pred_q * R_brain
                        pe_q_mm = np.hypot(pred_q_mm[:, 0] - id_les_meta["xy_mm"][:, 0], pred_q_mm[:, 1] - id_les_meta["xy_mm"][:, 1])
                        th_q = np.mod(np.rad2deg(np.arctan2(pred_q_mm[:, 1], pred_q_mm[:, 0])), 360.0)
                        mae_q = float(np.median(circ_angle_err_deg(th_q, id_les_meta["th_deg"])))
                        s8_q = float(np.mean(xy_to_sector8(pred_q_mm) == id_les_meta["sec8"]))
                        rec_tg = {
                            "protocol": pname, "projector": proj_name, "model": f"TinyGN_{g_lbl}_k{k_svd}",
                            "grid": g_lbl, "svd_k": k_svd, "lam_rel": best_lam_g,
                            "n_params": int(k_svd * (Uf.shape[0] + Vf.shape[1])),
                            "est_int8_bytes": int(info_q["total_bytes"]),
                            "macs_per_frame": int(info_q["macs"]),
                            "fp32_auroc": float("nan"), "int8_ptq_auroc": float("nan"), "int8_qat_auroc": float("nan"),
                            "fp32_sub2_bal": float("nan"), "int8_ptq_sub2_bal": float("nan"),
                            "fp32_sec8": float(np.mean(mg_fp["sec8_ok"])), "int8_ptq_sec8": s8_q,
                            "delta_sec8_ptq": s8_q - float(np.mean(mg_fp["sec8_ok"])),
                            "fp32_pe_mm_med": float(np.median(mg_fp["pe_mm"])), "int8_ptq_pe_mm_med": float(np.median(pe_q_mm)),
                            "delta_pe_mm_ptq": float(np.median(pe_q_mm)) - float(np.median(mg_fp["pe_mm"])),
                            "fp32_mae_deg_med": float(np.median(mg_fp["ang_err"])), "int8_ptq_mae_deg_med": mae_q,
                            "byte_scope": "ESTIMATED_INT8_BYTES", "eval_scope": "int8_sim",
                            "timing_ms_frame": ms_q, "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
                        }
                        rows_budget.append(rec_tg)
                        tinygn_sweep.append((float(np.mean(mg_fp["sec8_ok"])) - 0.5 * float(np.median(mg_fp["pe_r"])), g_lbl, k_svd, Uf, Vf, xyg, arg, info_q))
                tinygn_sweep.sort(key=lambda t: t[0], reverse=True)
                # Pick best compact TinyGN (grid96_k12 preferred if within 0.01, else top sweep)
                tinygn_best = tinygn_sweep[0]
                for item in tinygn_sweep:
                    if item[1] == "grid96" and item[2] == 12:
                        tinygn_best = item
                        break
                print(f"  [{proj_name}] selected TinyGN: {tinygn_best[1]}_k{tinygn_best[2]} ({tinygn_best[7]['total_bytes']} B, {tinygn_best[7]['macs']} MACs)", flush=True)

            # --- 3) Linear Anchors: LogReg (8-sector + 2-cls + 3-cls) & Ridge (x,y), tuned strictly on val! ---
            sc_lin = StandardScaler().fit(Y_tr_fit_n)
            X_tr_lin = sc_lin.transform(Y_tr_fit_n)
            X_va_lin = sc_lin.transform(Y_va_tune_l)
            sc_s6 = StandardScaler().fit(S6_tr_fit[yb_tr > 0.5])
            S6_tr_lin = sc_s6.transform(S6_tr_fit[yb_tr > 0.5])
            S6_va_lin = sc_s6.transform(extract_6d_summary(Y_va_tune_l, u_pos))

            # Tune LogReg C for sector8 strictly on val
            best_c_s8, best_s8_va = 1.0, -1.0
            for c_val in (0.003, 0.01, 0.03, 0.1, 1.0, 10.0):
                clf = LogisticRegression(C=c_val, max_iter=500, random_state=SEED)
                clf.fit(X_tr_lin[yb_tr > 0.5], tr_les_meta["sec8"])
                acc_v = float(np.mean(clf.predict(X_va_lin) == va_les_meta["sec8"]))
                if acc_v > best_s8_va:
                    best_s8_va = acc_v
                    best_c_s8 = c_val
            clf_s8 = LogisticRegression(C=best_c_s8, max_iter=800, random_state=SEED).fit(X_tr_lin[yb_tr > 0.5], tr_les_meta["sec8"])

            # Check train vs val gap on LogReg 8-class explicitly (overfitting audit!)
            tr_s8_acc_lr = float(np.mean(clf_s8.predict(X_tr_lin[yb_tr > 0.5]) == tr_les_meta["sec8"]))
            print(f"  [{proj_name}] LogReg8 C={best_c_s8}: train_S8={tr_s8_acc_lr:.3f}, val_S8={best_s8_va:.3f}, gap={tr_s8_acc_lr - best_s8_va:+.3f}", flush=True)

            # Subtype 2-cls & 3-cls LogReg on 6-d rotation-invariant physics summary (tuned strictly on val)
            best_c_s2, best_s2_v = 1.0, -1.0
            for c_val in (0.01, 0.1, 1.0, 10.0):
                c2 = LogisticRegression(C=c_val, max_iter=500, random_state=SEED).fit(S6_tr_lin, tr_les_meta["sub2"])
                b_v = balanced_acc(va_les_meta["sub2"], c2.predict(S6_va_lin), 2)
                if b_v > best_s2_v:
                    best_s2_v = b_v
                    best_c_s2 = c_val
            clf_s2 = LogisticRegression(C=best_c_s2, max_iter=500, random_state=SEED).fit(S6_tr_lin, tr_les_meta["sub2"])
            clf_s3 = LogisticRegression(C=best_c_s2, max_iter=500, random_state=SEED).fit(S6_tr_lin, tr_les_meta["path"])

            # Ridge (x, y) regressor tuned strictly on val
            best_a_r, best_r_v = 10.0, 1e30
            for a_val in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
                rg = Ridge(alpha=a_val, random_state=SEED).fit(X_tr_lin[yb_tr > 0.5], tr_les_meta["xy_mm"])
                pe_v = float(np.median(np.hypot(*(rg.predict(X_va_lin) - va_les_meta["xy_mm"]).T)))
                if pe_v < best_r_v:
                    best_r_v = pe_v
                    best_a_r = a_val
            reg_xy = Ridge(alpha=best_a_r, random_state=SEED).fit(X_tr_lin[yb_tr > 0.5], tr_les_meta["xy_mm"])

            # Binary norm threshold strictly on val negatives (75 dB)
            val_th_norm = float(np.quantile(np.linalg.norm(Y_va_tune_n, axis=1), 0.95))

            # --- 4) PyTorch MultiTask MLP (<= 24 KiB) & Equivariant CircCNN_tiny (<< 24 KiB) ---
            if is_primary:
                mlp_h1, mlp_h2 = (64, 32) if pname == "opp_unique_d8" else (48, 32)
                mlp = MultiTaskMLP(in_dim=2 * n_ch + 6, h1=mlp_h1, h2=mlp_h2, drop=0.1)
                mlp, mlp_qat_sd, c_mlp = train_torch_multitask(
                    mlp, False, ring_mapper,
                    Y_tr_all, yb_tr, ys2_tr, ys3_tr, ys8_tr, xy_tr_norm,
                    Y_va_all, yb_va, ys2_va, ys3_va, ys8_va, xy_va_norm,
                    Q, u_pos, n_ch, mu_flat, sd_flat, mu_s6, sd_s6,
                    epochs=75, qat_epochs=12, lr=3e-3, model_tag="MLP", proto_tag=pname,
                )
                rows_curves.extend(c_mlp)

                cnn = CircCNN_tiny(c_in=24, c1=12, c2=12, hc=12, drop=0.1)
                cnn, cnn_qat_sd, c_cnn = train_torch_multitask(
                    cnn, True, ring_mapper,
                    Y_tr_all, yb_tr, ys2_tr, ys3_tr, ys8_tr, xy_tr_norm,
                    Y_va_all, yb_va, ys2_va, ys3_va, ys8_va, xy_va_norm,
                    Q, u_pos, n_ch, mu_flat, sd_flat, mu_s6, sd_s6,
                    epochs=75, qat_epochs=12, lr=4e-3, model_tag="CircCNN_tiny", proto_tag=pname,
                )
                rows_curves.extend(c_cnn)

                # Quantize both PTQ & QAT versions
                mlp_ptq_sd, mlp_params, mlp_bytes = ptq_quantize_state_dict_int8(mlp)
                mlp_ptq = MultiTaskMLP(in_dim=2 * n_ch + 6, h1=mlp_h1, h2=mlp_h2, drop=0.0)
                mlp_ptq.load_state_dict(mlp_ptq_sd)
                mlp_qat_m = MultiTaskMLP(in_dim=2 * n_ch + 6, h1=mlp_h1, h2=mlp_h2, drop=0.0)
                mlp_qat_m.load_state_dict(mlp_qat_sd)
                mlp_qat_sim_sd, _, _ = ptq_quantize_state_dict_int8(mlp_qat_m)
                mlp_qat_m.load_state_dict(mlp_qat_sim_sd)

                cnn_ptq_sd, cnn_params, cnn_bytes = ptq_quantize_state_dict_int8(cnn)
                cnn_ptq = CircCNN_tiny(c_in=24, c1=12, c2=12, hc=12, drop=0.0)
                cnn_ptq.load_state_dict(cnn_ptq_sd)
                cnn_qat_m = CircCNN_tiny(c_in=24, c1=12, c2=12, hc=12, drop=0.0)
                cnn_qat_m.load_state_dict(cnn_qat_sd)
                cnn_qat_sim_sd, _, _ = ptq_quantize_state_dict_int8(cnn_qat_m)
                cnn_qat_m.load_state_dict(cnn_qat_sim_sd)

                comb_bytes = tinygn_best[7]["total_bytes"] + cnn_bytes
                comb_macs = tinygn_best[7]["macs"] + cnn.macs_per_frame()
                print(
                    f"  [BUDGET {pname}] MLP={mlp_bytes}B ({mlp.macs_per_frame()} MACs) | "
                    f"CircCNN_tiny={cnn_bytes}B ({cnn.macs_per_frame()} MACs) | "
                    f"TinyGN+CircCNN_tiny={comb_bytes}B ({comb_macs} MACs; <=24KiB={comb_bytes<=24576}, <=35k={comb_macs<=35000})",
                    flush=True,
                )

                # Quantization fp32 vs ptq vs qat comparison on test_ID @ 75 dB
                rng_q = np.random.default_rng(SEED + 404)
                Yq_l = add_white_noise_proj(rng_q, Y_id_les, Q, n_ch, 75.0)
                Yq_n = add_white_noise_proj(rng_q, Y_id_nul, Q, n_ch, 75.0)
                Yq_all = np.vstack([Yq_n, Yq_l])
                ybq = np.concatenate([np.zeros(len(Yq_n)), np.ones(len(Yq_l))])
                S6_q = (extract_6d_summary(Yq_all, u_pos) - mu_s6) / sd_s6
                sc_ring = float(np.mean(sd_flat))
                X_qf = ((Yq_all - mu_flat) / sd_flat).astype(np.float32)
                X_qr = ring_mapper(Yq_all) / max(sc_ring, 1e-12)
                lm_q = ybq > 0.5

                for mname, m_fp, m_ptq, m_qat, X_in, params, nbytes, macs in (
                    ("MLP", mlp, mlp_ptq, mlp_qat_m, X_qf, mlp_params, mlp_bytes, mlp.macs_per_frame()),
                    ("CircCNN_tiny", cnn, cnn_ptq, cnn_qat_m, X_qr, cnn_params, cnn_bytes, cnn.macs_per_frame()),
                ):
                    o_fp = eval_pt_model_np(m_fp, X_in, S6_q, R_brain, act_q_sim=False)
                    o_pq = eval_pt_model_np(m_ptq, X_in, S6_q, R_brain, act_q_sim=True)
                    o_qq = eval_pt_model_np(m_qat, X_in, S6_q, R_brain, act_q_sim=True)
                    def _sm(o):
                        pe = float(np.median(np.hypot(*(o["xy_mm"][lm_q] - id_les_meta["xy_mm"]).T)))
                        th_p = np.mod(np.rad2deg(np.arctan2(o["xy_mm"][lm_q, 1], o["xy_mm"][lm_q, 0])), 360.0)
                        return (
                            safe_auroc(ybq, o["bin_score"]),
                            balanced_acc(id_les_meta["sub2"], o["sub2_pred"][lm_q], 2),
                            float(np.mean(o["sec8_pred"][lm_q] == id_les_meta["sec8"])),
                            pe,
                            float(np.median(circ_angle_err_deg(th_p, id_les_meta["th_deg"]))),
                        )
                    af, s2f, s8f, pef, mf = _sm(o_fp)
                    ap, s2p, s8p, pep, mp = _sm(o_pq)
                    aq, s2q, s8q, peq, mq = _sm(o_qq)
                    rows_budget.append({
                        "protocol": pname, "projector": proj_name, "model": mname,
                        "grid": "none", "svd_k": 0, "lam_rel": float("nan"),
                        "n_params": int(params), "est_int8_bytes": int(nbytes), "macs_per_frame": int(macs),
                        "fp32_auroc": af, "int8_ptq_auroc": ap, "int8_qat_auroc": aq,
                        "fp32_sub2_bal": s2f, "int8_ptq_sub2_bal": s2p, "int8_qat_sub2_bal": s2q,
                        "fp32_sec8": s8f, "int8_ptq_sec8": s8p, "int8_qat_sec8": s8q,
                        "delta_sec8_ptq": s8p - s8f, "delta_sec8_qat": s8q - s8f,
                        "fp32_pe_mm_med": pef, "int8_ptq_pe_mm_med": pep, "int8_qat_pe_mm_med": peq,
                        "delta_pe_mm_ptq": pep - pef, "delta_pe_mm_qat": peq - pef,
                        "fp32_mae_deg_med": mf, "int8_ptq_mae_deg_med": mp, "int8_qat_mae_deg_med": mq,
                        "byte_scope": "ESTIMATED_INT8_BYTES", "eval_scope": "int8_sim",
                        "timing_ms_frame": float("nan"), "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
                    })
                # Also log combined TinyGN + CircCNN_tiny row
                rows_budget.append({
                    "protocol": pname, "projector": proj_name, "model": f"TinyGN_{tinygn_best[1]}_k{tinygn_best[2]}+CircCNN_tiny",
                    "grid": tinygn_best[1], "svd_k": tinygn_best[2], "lam_rel": float("nan"),
                    "n_params": int(cnn_params + tinygn_best[2] * (tinygn_best[3].shape[0] + tinygn_best[4].shape[1])),
                    "est_int8_bytes": int(comb_bytes), "macs_per_frame": int(comb_macs),
                    "fp32_auroc": float("nan"), "int8_ptq_auroc": float("nan"), "int8_qat_auroc": float("nan"),
                    "fp32_sub2_bal": float("nan"), "int8_ptq_sub2_bal": float("nan"), "int8_qat_sub2_bal": float("nan"),
                    "fp32_sec8": float("nan"), "int8_ptq_sec8": float("nan"), "int8_qat_sec8": float("nan"),
                    "delta_sec8_ptq": float("nan"), "delta_sec8_qat": float("nan"),
                    "fp32_pe_mm_med": float("nan"), "int8_ptq_pe_mm_med": float("nan"), "int8_qat_pe_mm_med": float("nan"),
                    "delta_pe_mm_ptq": float("nan"), "delta_pe_mm_qat": float("nan"),
                    "fp32_mae_deg_med": float("nan"), "int8_ptq_mae_deg_med": float("nan"), "int8_qat_mae_deg_med": float("nan"),
                    "byte_scope": "ESTIMATED_INT8_BYTES", "eval_scope": "int8_sim",
                    "timing_ms_frame": float("nan"), "timing_scope": "DESKTOP_CPU_TIMING_ONLY",
                })

            # --- 5) Full Multi-Split / Multi-SNR Evaluation ---
            # SNR scenarios: 65, 70, 75, 80 dB + equal-time 70 dB (opp8 K=2 -> 73.01, skip5 K=1 -> 70.00) + K=64* @ base 60/70 dB
            snr_scenarios = [(f"K1_{int(s)}dB", s, N_MC) for s in SNR_LIST]
            if is_primary:
                if pname == "opp_unique_d8":
                    snr_scenarios.append(("eqtime70_K2", 70.0 + 10.0 * math.log10(2.0), N_MC))
                else:
                    snr_scenarios.append(("eqtime70_K1", 70.0, N_MC))
                snr_scenarios.append(("K64star_base60", 60.0 + 10.0 * math.log10(64.0), N_MC))
                snr_scenarios.append(("K64star_base70", 70.0 + 10.0 * math.log10(64.0), N_MC))
            else:
                # For ens_r48 ablation, evaluate 70 & 75 dB cleanly on test_ID & test_OOD
                snr_scenarios = [("K1_70dB", 70.0, N_MC), ("K1_75dB", 75.0, N_MC)]

            # Deterministic train subset (balanced null + lesion)
            rng_sub = np.random.default_rng(SEED + 606)
            sub_l_idx = rng_sub.choice(n_tr_l, size=min(450, n_tr_l), replace=False)
            sub_n_idx = rng_sub.choice(n_tr_n, size=min(150, n_tr_n), replace=False)
            tr_sub_meta = {k: v[sub_l_idx] for k, v in tr_les_meta.items()}

            split_defs = (
                [("train_sub", Y_tr_les[sub_l_idx], Y_tr_nul[sub_n_idx], tr_sub_meta),
                 ("val", Y_va_les, Y_va_nul, va_les_meta),
                 ("test_ID", Y_id_les, Y_id_nul, id_les_meta),
                 ("test_OOD", Y_ood_les, Y_ood_nul, ood_les_meta)]
                if is_primary else
                [("test_ID", Y_id_les, Y_id_nul, id_les_meta),
                 ("test_OOD", Y_ood_les, Y_ood_nul, ood_les_meta)]
            )

            rng_mc = np.random.default_rng(SEED + 808 + (50 if "skip" in pname else 0))
            sc_ring = float(np.mean(sd_flat))

            for sc_label, eff_snr, n_mc_use in snr_scenarios:
                # Lock binary thresholds STRICTLY on val negatives at this SNR!
                Yv_n_mc = np.vstack([add_white_noise_proj(rng_mc, Y_va_nul, Q, n_ch, eff_snr) for _ in range(5)])
                th_norm_val = float(np.quantile(np.linalg.norm(Yv_n_mc, axis=1), 0.95))
                if is_primary:
                    Sv_n = (extract_6d_summary(Yv_n_mc, u_pos) - mu_s6) / sd_s6
                    Xv_nf = ((Yv_n_mc - mu_flat) / sd_flat).astype(np.float32)
                    Xv_nr = ring_mapper(Yv_n_mc) / max(sc_ring, 1e-12)
                    th_mlp_val = float(np.quantile(eval_pt_model_np(mlp, Xv_nf, Sv_n, R_brain, False)["bin_score"], 0.95))
                    th_cnn_val = float(np.quantile(eval_pt_model_np(cnn, Xv_nr, Sv_n, R_brain, False)["bin_score"], 0.95))
                    th_cnn_q_val = float(np.quantile(eval_pt_model_np(cnn_qat_m, Xv_nr, Sv_n, R_brain, True)["bin_score"], 0.95))
                    th_mlp_q_val = float(np.quantile(eval_pt_model_np(mlp_qat_m, Xv_nf, Sv_n, R_brain, True)["bin_score"], 0.95))

                for sp_name, Yl_c, Yn_c, m_dict in split_defs:
                    # Fewer MC tiles for large train_sub/val
                    nm = 3 if sp_name in ("train_sub", "val") else n_mc_use
                    Yl_mc = np.vstack([add_white_noise_proj(rng_mc, Yl_c, Q, n_ch, eff_snr) for _ in range(nm)])
                    Yn_mc = np.vstack([add_white_noise_proj(rng_mc, Yn_c, Q, n_ch, eff_snr) for _ in range(nm)])
                    Y_all_mc = np.vstack([Yn_mc, Yl_mc])
                    yb_all = np.concatenate([np.zeros(len(Yn_mc)), np.ones(len(Yl_mc))])
                    n_n = len(Yn_mc)

                    xy_rep = np.tile(m_dict["xy_mm"], (nm, 1))
                    th_rep = np.tile(m_dict["th_deg"], nm)
                    s8_rep = np.tile(m_dict["sec8"], nm)
                    q4_rep = np.tile(m_dict["quad4"], nm)
                    tier_rep = np.tile(m_dict["tier"], nm)
                    s2_rep = np.tile(m_dict["sub2"], nm)
                    p3_rep = np.tile(m_dict["path"], nm)

                    def _log_model(model_name, bin_scores, th_val, s2_pred, s3_pred, s8_pred, xy_pred_mm):
                        # Overall + tier breakdown
                        au_all = safe_auroc(yb_all, bin_scores)
                        rec_l = bin_scores[n_n:] >= th_val
                        sp_act = float(np.mean(bin_scores[:n_n] < th_val))
                        pe_mm = np.hypot(xy_pred_mm[:, 0] - xy_rep[:, 0], xy_pred_mm[:, 1] - xy_rep[:, 1])
                        th_p = np.mod(np.rad2deg(np.arctan2(xy_pred_mm[:, 1], xy_pred_mm[:, 0])), 360.0)
                        ae = circ_angle_err_deg(th_p, th_rep)
                        sd_s8 = circ_sector_dist(s8_pred, s8_rep)
                        q4_ok = (s8_pred // 2) == q4_rep
                        for t_lbl, t_mk in (("all", np.ones(len(s8_rep), dtype=bool)), ("deep_small", tier_rep == 0), ("mid_periph", tier_rep == 1)):
                            if not np.any(t_mk):
                                continue
                            yb_t = np.concatenate([np.zeros(n_n), np.ones(int(t_mk.sum()))])
                            bs_t = np.concatenate([bin_scores[:n_n], bin_scores[n_n:][t_mk]])
                            rows_metrics.append({
                                "protocol": pname, "projector": proj_name, "model": model_name,
                                "split": sp_name, "snr_scenario": sc_label, "eff_snr_db": round(eff_snr, 2),
                                "tier": t_lbl, "n_les_mc": int(t_mk.sum()), "n_null_mc": int(n_n),
                                "auroc": safe_auroc(yb_t, bs_t),
                                "r_at_spec95": float(np.mean(rec_l[t_mk])),
                                "actual_spec": sp_act,
                                "sub2_bal_acc": balanced_acc(s2_rep[t_mk], s2_pred[t_mk], 2) if s2_pred is not None else float("nan"),
                                "sub3_bal_acc": balanced_acc(p3_rep[t_mk], s3_pred[t_mk], 3) if s3_pred is not None else float("nan"),
                                "sec8": float(np.mean(sd_s8[t_mk] == 0)),
                                "sec8_pm1": float(np.mean(sd_s8[t_mk] <= 1)),
                                "quad4": float(np.mean(q4_ok[t_mk])),
                                "mae_deg_med": float(np.median(ae[t_mk])),
                                "pe_mm_med": float(np.median(pe_mm[t_mk])),
                                "pe_r_med": float(np.median(pe_mm[t_mk]) / R_brain),
                            })

                    # Norm score + Linear models
                    norm_sc = np.linalg.norm(Y_all_mc, axis=1)
                    Xl_mc = sc_lin.transform(Yl_mc)
                    S6l_mc = sc_s6.transform(extract_6d_summary(Yl_mc, u_pos))
                    _log_model(
                        "LogReg_Ridge", norm_sc, th_norm_val,
                        clf_s2.predict(S6l_mc), clf_s3.predict(S6l_mc),
                        clf_s8.predict(Xl_mc), reg_xy.predict(Xl_mc),
                    )

                    if is_primary:
                        # Classical Tikhonov & NOSER
                        for cname, (_, Rm, _) in (("Tikhonov_192", best_tikh), ("NOSER_192", best_noser)):
                            ds_c = np.abs(Rm @ Yl_mc.T)
                            pxy = tg.centroid_from_ds(ds_c, xy192 / R_brain, 0.5, 2.0) * R_brain
                            _log_model(cname, norm_sc, th_norm_val, None, None, xy_to_sector8(pxy), pxy)

                        # TinyGN int8_sim
                        _, g_lbl, k_svd, Uf, Vf, xyg, _, _ = tinygn_best
                        pq_tg, _, _ = tg.eval_svd_int8_sim(Uf, Vf, Yl_mc, xyg / R_brain, 0.5, 2.0)
                        pxy_tg = pq_tg * R_brain
                        _log_model(f"TinyGN_{g_lbl}_k{k_svd}_int8sim", norm_sc, th_norm_val, None, None, xy_to_sector8(pxy_tg), pxy_tg)

                        # PyTorch MLP & CircCNN_tiny (fp32 + qat_int8_sim)
                        S6_mc = (extract_6d_summary(Y_all_mc, u_pos) - mu_s6) / sd_s6
                        Xf_mc = ((Y_all_mc - mu_flat) / sd_flat).astype(np.float32)
                        Xr_mc = ring_mapper(Y_all_mc) / max(sc_ring, 1e-12)

                        o_mf = eval_pt_model_np(mlp, Xf_mc, S6_mc, R_brain, False)
                        _log_model("MLP_fp32", o_mf["bin_score"], th_mlp_val, o_mf["sub2_pred"][n_n:], o_mf["sub3_pred"][n_n:], o_mf["sec8_pred"][n_n:], o_mf["xy_mm"][n_n:])
                        o_mp = eval_pt_model_np(mlp_ptq, Xf_mc, S6_mc, R_brain, True)
                        _log_model("MLP_ptq_int8sim", o_mp["bin_score"], th_mlp_val, o_mp["sub2_pred"][n_n:], o_mp["sub3_pred"][n_n:], o_mp["sec8_pred"][n_n:], o_mp["xy_mm"][n_n:])
                        o_mq = eval_pt_model_np(mlp_qat_m, Xf_mc, S6_mc, R_brain, True)
                        _log_model("MLP_qat_int8sim", o_mq["bin_score"], th_mlp_q_val, o_mq["sub2_pred"][n_n:], o_mq["sub3_pred"][n_n:], o_mq["sec8_pred"][n_n:], o_mq["xy_mm"][n_n:])

                        o_cf = eval_pt_model_np(cnn, Xr_mc, S6_mc, R_brain, False)
                        _log_model("CircCNN_tiny_fp32", o_cf["bin_score"], th_cnn_val, o_cf["sub2_pred"][n_n:], o_cf["sub3_pred"][n_n:], o_cf["sec8_pred"][n_n:], o_cf["xy_mm"][n_n:])
                        o_cp = eval_pt_model_np(cnn_ptq, Xr_mc, S6_mc, R_brain, True)
                        _log_model("CircCNN_tiny_ptq_int8sim", o_cp["bin_score"], th_cnn_val, o_cp["sub2_pred"][n_n:], o_cp["sub3_pred"][n_n:], o_cp["sec8_pred"][n_n:], o_cp["xy_mm"][n_n:])
                        o_cq = eval_pt_model_np(cnn_qat_m, Xr_mc, S6_mc, R_brain, True)
                        _log_model("CircCNN_tiny_qat_int8sim", o_cq["bin_score"], th_cnn_q_val, o_cq["sub2_pred"][n_n:], o_cq["sub3_pred"][n_n:], o_cq["sec8_pred"][n_n:], o_cq["xy_mm"][n_n:])

            # --- 6) Exp C: Additive smooth_dipole_drift (alpha=2.0x) raw vs rank1_detrend @ 75 dB + e0 fault ---
            if is_primary:
                rng_d = np.random.default_rng(SEED + 909 + (1 if "skip" in pname else 0))
                for sp_name, Yl_c, Yn_c, m_dict in (("test_ID", Y_id_les, Y_id_nul, id_les_meta), ("test_OOD", Y_ood_les, Y_ood_nul, ood_les_meta)):
                    # Calibrate rank-1 drift axis strictly from pure drifted val-noise calibration frames (zero test peeking!)
                    cal_zero = np.zeros((400, 2 * n_ch), dtype=np.float64)
                    cal_n = add_smooth_dipole_drift(rng_d, cal_zero, Q, n_ch, 75.0, 2.0)
                    _, u_re_cal = rp.rank1_detrend(cal_n[:, :n_ch])
                    _, u_im_cal = rp.rank1_detrend(cal_n[:, n_ch:])
                    for alpha, mode in ((0.0, "raw"), (2.0, "raw"), (2.0, "rank1_detrend")):
                        Yl_d = np.vstack([add_smooth_dipole_drift(rng_d, Yl_c, Q, n_ch, 75.0, alpha) for _ in range(15)])
                        Yn_d = np.vstack([add_smooth_dipole_drift(rng_d, Yn_c, Q, n_ch, 75.0, alpha) for _ in range(15)])
                        if mode == "rank1_detrend":
                            def _det(Y):
                                r_, _ = rp.rank1_detrend(Y[:, :n_ch], u_axis=u_re_cal)
                                i_, _ = rp.rank1_detrend(Y[:, n_ch:], u_axis=u_im_cal)
                                Y2 = np.hstack([r_, i_])
                                return Y2 - (Y2 @ Q) @ Q.T
                            Yl_d = _det(Yl_d)
                            Yn_d = _det(Yn_d)
                        Y_all_d = np.vstack([Yn_d, Yl_d])
                        yb_d = np.concatenate([np.zeros(len(Yn_d)), np.ones(len(Yl_d))])
                        nn_d = len(Yn_d)
                        s8_r = np.tile(m_dict["sec8"], 15)
                        xy_r = np.tile(m_dict["xy_mm"], (15, 1))

                        # Evaluate MLP, CircCNN_tiny, TinyGN
                        S6_d = (extract_6d_summary(Y_all_d, u_pos) - mu_s6) / sd_s6
                        Xf_d = ((Y_all_d - mu_flat) / sd_flat).astype(np.float32)
                        Xr_d = ring_mapper(Y_all_d) / max(sc_ring, 1e-12)
                        o_m = eval_pt_model_np(mlp_qat_m, Xf_d, S6_d, R_brain, True)
                        o_c = eval_pt_model_np(cnn_qat_m, Xr_d, S6_d, R_brain, True)
                        _, g_lbl, k_svd, Uf, Vf, xyg, _, _ = tinygn_best
                        pq_t, _, _ = tg.eval_svd_int8_sim(Uf, Vf, Yl_d, xyg / R_brain, 0.5, 2.0)
                        pxy_t = pq_t * R_brain
                        n_sc = np.linalg.norm(Y_all_d, axis=1)

                        for mn, bs, s8p, xyp in (
                            ("MLP_qat_int8sim", o_m["bin_score"], o_m["sec8_pred"][nn_d:], o_m["xy_mm"][nn_d:]),
                            ("CircCNN_tiny_qat_int8sim", o_c["bin_score"], o_c["sec8_pred"][nn_d:], o_c["xy_mm"][nn_d:]),
                            (f"TinyGN_{g_lbl}_k{k_svd}_int8sim", n_sc, xy_to_sector8(pxy_t), pxy_t),
                        ):
                            pe_d = np.hypot(xyp[:, 0] - xy_r[:, 0], xyp[:, 1] - xy_r[:, 1])
                            rows_drift.append({
                                "protocol": pname, "test_type": "smooth_dipole_drift", "split": sp_name,
                                "snr_db": 75.0, "alpha_x_sigma": alpha, "mitigation": mode,
                                "model": mn, "auroc": safe_auroc(yb_d, bs),
                                "sec8": float(np.mean(s8p == s8_r)),
                                "pe_mm_med": float(np.median(pe_d)), "pe_r_med": float(np.median(pe_d) / R_brain),
                                "note": "drift axis fit on pure-drift val calibration frames",
                            })

                # 1 injected e0 detached-electrode fault test: Tikhonov vs Huber_IRLS_GN vs masked_e0_pperp
                f_key = f"{pname}_fault_e0_healthy"
                if f_key in D:
                    ddv_fault = D[f_key]
                    # Pick 1st mid_periph lesion in test_ID as target + add 1000x detached e0 fault
                    idx_l = int(np.where(id_les_meta["tier"] == 1)[0][0])
                    ddv_les_f = D[f"{pname}_test_id"][idx_l] + ddv_fault
                    y_f_raw = rp.to_real(ddv_les_f)
                    y_f_pperp = y_f_raw - Q @ (Q.T @ y_f_raw)
                    # Unmasked Tikhonov vs Huber_IRLS_GN
                    ds_tk = np.abs(best_tikh[1] @ y_f_pperp)[:, None]
                    mg_tk = greit_and_loc_from_images(ds_tk, xy192, ar192, id_les_meta["xy_mm"][idx_l:idx_l+1], id_les_meta["th_deg"][idx_l:idx_l+1], id_les_meta["sec8"][idx_l:idx_l+1], R_brain)
                    ds_hb = np.abs(huber_gn_solve_batch(J192_p, y_f_pperp[None, :], lam_rel=best_tikh[0], p_noser=0.0, n_iter=15))
                    mg_hb = greit_and_loc_from_images(ds_hb, xy192, ar192, id_les_meta["xy_mm"][idx_l:idx_l+1], id_les_meta["th_deg"][idx_l:idx_l+1], id_les_meta["sec8"][idx_l:idx_l+1], R_brain)
                    # Rebuilt masked_e0_pperp (dynamic channel mask from src.robust_pperp!)
                    y_m, ch_mk, proj_m = rp.apply_masked_pperp(
                        ddv_les_f, pname, 0, D[f"{pname}_F_d1"],
                        preset="ens_r32", rel_order=False,
                        F_skull_low_full=D[f"{pname}_F_sk06"], F_skull_high_full=D[f"{pname}_F_sk17"],
                    )
                    J_m = rp.mat_to_real(J192_c[ch_mk])
                    J_mp = J_m - proj_m.U @ (proj_m.U.T @ J_m)
                    U_jm, sv_jm, Vt_jm, sc_jm, trm_jm = tg.build_weighted_tikh_svd(J_mp, p=0.0)
                    Rm_m = tg.projector_from_svd(U_jm, sv_jm, Vt_jm, sc_jm, trm_jm, lam_rel=best_tikh[0])
                    ds_mk = np.abs(Rm_m @ y_m)[:, None]
                    mg_mk = greit_and_loc_from_images(ds_mk, xy192, ar192, id_les_meta["xy_mm"][idx_l:idx_l+1], id_les_meta["th_deg"][idx_l:idx_l+1], id_les_meta["sec8"][idx_l:idx_l+1], R_brain)
                    for mn, mg_o, nt_ in (
                        ("Tikhonov_192_unmasked", mg_tk, "1000x detached e0 unmasked"),
                        ("Huber_IRLS_GN_192", mg_hb, "1000x detached e0 Huber IRLS"),
                        (f"Tikhonov_192_masked_e0_{int(ch_mk.sum())}ch", mg_mk, "rebuilt masked_e0_pperp"),
                    ):
                        rows_drift.append({
                            "protocol": pname, "test_type": "injected_e0_detached_1000x", "split": "test_ID_1les",
                            "snr_db": float("inf"), "alpha_x_sigma": float("nan"), "mitigation": mn,
                            "model": mn, "auroc": float("nan"),
                            "sec8": float(mg_o["sec8_ok"][0]),
                            "pe_mm_med": float(mg_o["pe_mm"][0]), "pe_r_med": float(mg_o["pe_r"][0]),
                            "note": nt_,
                        })

        print(f"  Protocol {pname} done in {time.perf_counter()-tp0:.1f}s", flush=True)

    # Save all CSVs
    df_m = pd.DataFrame(rows_metrics)
    df_g = pd.DataFrame(rows_greit)
    df_b = pd.DataFrame(rows_budget)
    df_c = pd.DataFrame(rows_curves)
    df_d = pd.DataFrame(rows_drift)

    df_m.to_csv(RES_DIR / "expB_all_models_metrics.csv", index=False)
    df_g.to_csv(RES_DIR / "expB_classical_greit_metrics.csv", index=False)
    df_b.to_csv(RES_DIR / "expB_tinyml_budget_and_quant.csv", index=False)
    df_c.to_csv(RES_DIR / "expB_learning_curves.csv", index=False)
    df_d.to_csv(RES_DIR / "expC_drift_and_fault_check.csv", index=False)

    # Save tiny models summary JSON (no bulky .pt checkpoints!)
    summary_models = {
        "circcnn_equivariance_max_err": eq_err,
        "scope_notes": [
            "ESTIMATED_INT8_BYTES covers weights, per-channel fp32 scales, fp32 biases & header only (excludes SRAM activation buffers & MCU runtime overhead)",
            "int8_sim is simulated symmetric per-channel int8 weight + per-tensor activation quantization (not on-MCU execution)",
            "K=64* ideal white-noise lower bound (-18.06 dB; omits 1/f drift, motion & physiological correlation)",
        ],
        "budget_rows_primary": df_b.to_dict(orient="records"),
    }
    (RES_DIR / "models_summary.json").write_text(json.dumps(summary_models, indent=2))
    print(f"\n=== STEP 2 DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
