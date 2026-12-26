"""Main experiment runner for Stage 3B-Explore-TinyGN.

Covers:
  Step 1: Unclipped lambda sweep (1..10,000), GCV/L-curve sanity check, and NOSER
          column-sensitivity depth weighting (p in {0, 0.25, 0.50, 0.75, 1.0})
          on 4-layer CEM elliptical head (head_coarse -> head_fine).
  Step 2: <= 24 KiB MCU Flash co-existence (TinyGN coarse ROI grid + SVD + int8_sim
          AND CircCNN_tiny binary detector + int8_sim) on skip5_d6 and hybrid_full.
  Step 3: Physiological scalp thickness (6.5-7.6 mm vs 12.2-14.3 mm) comparison AND
          joint elastic-belt jitter + 1-el 5x loose-contact stress test.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"
CEM_SCRIPTS = EXP_DIR.parent / "stage3b_explore_cem" / "scripts"
ML_SCRIPTS = EXP_DIR.parent / "stage3b_explore_ml" / "scripts"

sys.path.append(str(SCRIPT_DIR))
sys.path.append(str(CEM_SCRIPTS))
sys.path.append(str(ML_SCRIPTS))

from cem_fem import (
    CEMForward,
    CEMMesh,
    SIGMA_EDEMA,
    SIGMA_TUMOR,
    add_inclusion,
    angle_to_sector8,
    angular_err_deg,
    build_cem_protocols,
    build_head_mesh,
    extract_voltages,
    head_conductivity,
    touching_electrode_mask,
)
from numpy_circcnn import TinyCircular1DCNN, _quant_sym_int8_tensor, _quant_sym_int8_last
from step0_probe import build_jittered_head_mesh

SEED = 42
Z0 = 0.01  # Ohm * m^2 (2D unit-depth slice h_z = 1 m)


def add_awgn(v: np.ndarray, v_ref_norm: float, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    m = v.shape[1]
    sigma_ch = (v_ref_norm * (10.0 ** (-snr_db / 20.0))) / np.sqrt(float(m))
    return v + rng.normal(0.0, 1.0, size=v.shape) * sigma_ch


def add_awgn_per_sample(v: np.ndarray, v_ref_norm: float, snr_db_vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    m = v.shape[1]
    sigma_ch = (v_ref_norm * (10.0 ** (-snr_db_vec / 20.0))) / np.sqrt(float(m))
    return v + rng.normal(0.0, 1.0, size=v.shape) * sigma_ch[:, None]


def sample_brain_anomalies(
    rng: np.random.Generator,
    mesh: CEMMesh,
    n_samples: int,
    r_brain_max: float = 0.72,
    r_center_min: float = 0.12,
    r_center_max: float = 0.56,
    r_inc_min_norm: float = 0.06,
    r_inc_max_norm: float = 0.14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample balanced (50% edema, 50% tumor) inclusions strictly inside brain."""
    r_eff = np.sqrt(mesh.a * mesh.b)
    cx = np.zeros(n_samples)
    cy = np.zeros(n_samples)
    ri = np.zeros(n_samples)
    si = np.zeros(n_samples)
    for k in range(n_samples):
        th = rng.uniform(0.0, 2.0 * np.pi)
        r_inc_n = rng.uniform(r_inc_min_norm, r_inc_max_norm)
        r_max_eff = min(r_center_max, (r_brain_max - 0.02) - r_inc_n)
        r_c = np.sqrt(rng.uniform(r_center_min ** 2, r_max_eff ** 2))
        cx[k] = r_c * mesh.a * np.cos(th)
        cy[k] = r_c * mesh.b * np.sin(th)
        ri[k] = r_inc_n * r_eff
        if k % 2 == 0:
            si[k] = rng.uniform(0.118, 0.160)  # edema
        else:
            si[k] = rng.uniform(0.250, 0.500)  # tumor
    return cx, cy, ri, si


def eval_loc(pred_xy: np.ndarray, true_xy: np.ndarray) -> Dict[str, float]:
    err_vec = np.linalg.norm(pred_xy - true_xy, axis=1)
    r_true = np.linalg.norm(true_xy, axis=1)
    r_pred = np.linalg.norm(pred_xy, axis=1)
    ang = angular_err_deg(pred_xy, true_xy)
    s8_t = np.array([angle_to_sector8(x, y) for x, y in true_xy])
    s8_p = np.array([angle_to_sector8(x, y) for x, y in pred_xy])
    slope = float(np.polyfit(r_true, r_pred, 1)[0]) if np.std(r_true) > 1e-12 else float("nan")
    m_deep = r_true <= 0.28
    m_mid = (r_true > 0.28) & (r_true <= 0.44)
    m_shal = r_true > 0.44
    return {
        "pe_r_mean": float(np.mean(err_vec)),
        "pe_r_median": float(np.median(err_vec)),
        "pe_r_deep": float(np.mean(err_vec[m_deep])) if np.any(m_deep) else float("nan"),
        "pe_r_mid": float(np.mean(err_vec[m_mid])) if np.any(m_mid) else float("nan"),
        "pe_r_shallow": float(np.mean(err_vec[m_shal])) if np.any(m_shal) else float("nan"),
        "abs_dr_med": float(np.median(np.abs(r_pred - r_true))),
        "abs_dr_mean": float(np.mean(np.abs(r_pred - r_true))),
        "ang_med_deg": float(np.median(ang)),
        "ang_mean_deg": float(np.mean(ang)),
        "s8_acc": float(np.mean(s8_p == s8_t)),
        "r_bias_slope": slope,
    }


def centroid_from_ds(ds_abs: np.ndarray, xy_norm: np.ndarray, thresh_frac: float = 0.5, power: float = 2.0) -> np.ndarray:
    """ds_abs: (N_pts, N_samp) >= 0 -> predicted (N_samp, 2) normalized coordinates."""
    mx = np.max(ds_abs, axis=0, keepdims=True)
    mx = np.where(mx > 0.0, mx, 1.0)
    w = np.where(ds_abs >= thresh_frac * mx, ds_abs ** power, 0.0)
    w_sum = np.sum(w, axis=0)
    bad = w_sum <= 0.0
    if np.any(bad):
        idx = np.argmax(ds_abs[:, bad], axis=0)
        w[:, bad] = 0.0
        w[idx, bad] = 1.0
        w_sum[bad] = 1.0
    w_norm = w / w_sum[None, :]
    return np.stack([xy_norm[:, 0] @ w_norm, xy_norm[:, 1] @ w_norm], axis=1)


def build_weighted_tikh_svd(J: np.ndarray, p: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute SVD of J_w = J @ diag(s^-p) so arbitrary lambda_rel projectors are instant."""
    s = np.linalg.norm(J, axis=0)
    s_safe = np.where(s > 0.0, s, 1.0)
    scale = s_safe ** (-p)
    Jw = J * scale[None, :]
    U, sv, Vt = np.linalg.svd(Jw, full_matrices=False)
    tr_mean = float(np.sum(sv ** 2) / J.shape[0])
    return U, sv, Vt, scale, tr_mean


def projector_from_svd(U: np.ndarray, sv: np.ndarray, Vt: np.ndarray, scale: np.ndarray, tr_mean: float, lam_rel: float) -> np.ndarray:
    """Return R_w = diag(scale) @ J_w^T (J_w J_w^T + lam I)^{-1} of shape (N_roi, M)."""
    lam = lam_rel * tr_mean
    filt = sv / (sv ** 2 + lam)  # (r,)
    # R_w = (scale[:, None] * Vt.T) @ diag(filt) @ U.T
    return (scale[:, None] * (Vt.T * filt[None, :])) @ U.T


def gcv_and_lcurve(U: np.ndarray, sv: np.ndarray, tr_mean: float, dV: np.ndarray, lam_grid: np.ndarray) -> Tuple[float, float]:
    """Compute median GCV-suggested and L-curve maximum-curvature lambda_rel across frames in dV."""
    M = dV.shape[1]
    C = dV @ U  # (N, M)
    C2 = C ** 2
    sv2 = sv ** 2

    # GCV across lam_grid
    gcv_vals = np.empty((dV.shape[0], len(lam_grid)), dtype=np.float64)
    res_norm = np.empty_like(gcv_vals)
    sol_norm = np.empty_like(gcv_vals)
    for j, lr in enumerate(lam_grid):
        lam = lr * tr_mean
        denom = sv2 + lam
        r_fac = (lam / denom) ** 2
        x_fac = sv2 / (denom ** 2)
        res2 = C2 @ r_fac
        sol2 = C2 @ x_fac
        df = float(np.sum(sv2 / denom))
        gcv_vals[:, j] = res2 / max((M - df) ** 2, 1e-12)
        res_norm[:, j] = np.sqrt(np.maximum(res2, 1e-30))
        sol_norm[:, j] = np.sqrt(np.maximum(sol2, 1e-30))

    gcv_idx = np.argmin(gcv_vals, axis=1)
    gcv_lam_med = float(np.median(lam_grid[gcv_idx]))

    # L-curve max discrete curvature (on log10 residuals vs log10 solution norm)
    l_idx = np.zeros(dV.shape[0], dtype=int)
    log_r = np.log(res_norm)
    log_x = np.log(sol_norm)
    # Parameterize smoothly with uniform step in log(lam)
    log_lam = np.log(lam_grid)
    for i in range(dV.shape[0]):
        xi = log_r[i]
        yi = log_x[i]
        d1x = np.gradient(xi, log_lam)
        d1y = np.gradient(yi, log_lam)
        d2x = np.gradient(d1x, log_lam)
        d2y = np.gradient(d1y, log_lam)
        num = d1x * d2y - d1y * d2x
        den = (d1x ** 2 + d1y ** 2) ** 1.5 + 1e-30
        curv = num / den
        # Avoid endpoints
        curv[:2] = -1e30
        curv[-2:] = -1e30
        l_idx[i] = int(np.argmax(curv))
    l_lam_med = float(np.median(lam_grid[l_idx]))
    return gcv_lam_med, l_lam_med


def build_polar_grid_projector(mesh: CEMMesh, roi_mask: np.ndarray, r_brain: float, n_r: int, n_th: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build area-averaged projection matrix P (G, N_roi) and cell coords xy_norm (G, 2)."""
    xy = np.stack([mesh.tri_centroid[roi_mask, 0] / mesh.a, mesh.tri_centroid[roi_mask, 1] / mesh.b], axis=1)
    area = mesh.tri_area[roi_mask]
    rn = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)
    th = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)

    # Equal-area radial ring boundaries
    r_edges = r_brain * np.sqrt(np.linspace(0.0, 1.0, n_r + 1))
    ir = np.clip(np.searchsorted(r_edges, rn, side="right") - 1, 0, n_r - 1)
    ith = np.clip(np.floor(th / (2.0 * np.pi / n_th)).astype(int), 0, n_th - 1)
    cell_id = ir * n_th + ith

    G = n_r * n_th
    N_roi = int(np.sum(roi_mask))
    P = np.zeros((G, N_roi), dtype=np.float64)
    xy_g = np.zeros((G, 2), dtype=np.float64)
    empty = 0
    for g in range(G):
        m = cell_id == g
        if np.any(m):
            a_sum = float(np.sum(area[m]))
            P[g, m] = area[m] / a_sum
            xy_g[g] = (area[m] @ xy[m]) / a_sum
        else:
            empty += 1
            ri = g // n_th
            ti = g % n_th
            rc = 0.5 * (r_edges[ri] + r_edges[ri + 1])
            tc = (ti + 0.5) * (2.0 * np.pi / n_th)
            xy_g[g] = [rc * np.cos(tc), rc * np.sin(tc)]
            # Nearest triangle fallback
            d2 = np.sum((xy - xy_g[g]) ** 2, axis=1)
            P[g, int(np.argmin(d2))] = 1.0
    if empty > 0:
        print(f"  [WARN] Polar grid ({n_r}x{n_th}={G}) had {empty} empty cells (filled via nearest triangle).")
    return P, xy_g


def eval_direct_int8_sim(R_mat: np.ndarray, dV: np.ndarray, xy_norm: np.ndarray, th: float, power: float = 2.0) -> Tuple[np.ndarray, float, Dict[str, int]]:
    """Simulate per-row symmetric int8 direct matrix-vector multiply R_mat @ dV."""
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
    ms_per_frame = 1e3 * (time.perf_counter() - t0) / N
    bytes_info = {
        "weights_bytes": int(G * M),
        "scales_bytes": int(4 * G),
        "coords_bytes": int(8 * G),
        "header_bytes": 4,
        "total_bytes": int(G * M + 12 * G + 4),
        "macs": int(G * M),
    }
    return pred, ms_per_frame, bytes_info


def eval_svd_int8_sim(
    U_f: np.ndarray, V_f: np.ndarray, dV: np.ndarray, xy_norm: np.ndarray, th: float, power: float = 2.0
) -> Tuple[np.ndarray, float, Dict[str, int]]:
    """Simulate int8 SVD low-rank matvec: h = V_f @ dV, ds = |U_f @ h|.

    U_f: (G, k), V_f: (k, M) with sqrt(S_k) folded symmetrically into both factors.
    Per-column (mode) int8 scales for U_f (4*k B) + per-row (mode) int8 scales for V_f (4*k B).
    """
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
    ms_per_frame = 1e3 * (time.perf_counter() - t0) / N
    bytes_info = {
        "weights_bytes": int(k * (G + M)),
        "scales_bytes": int(8 * k),
        "coords_bytes": int(8 * G),
        "header_bytes": 4,
        "total_bytes": int(k * (G + M) + 8 * k + 8 * G + 4),
        "macs": int(k * (G + M)),
    }
    return pred, ms_per_frame, bytes_info


def reshape_for_circcnn(X: np.ndarray, proto_name: str) -> np.ndarray:
    """Reshape normalized (N, M) voltage vector into canonical (N, 16, C) CircCNN ring tensor."""
    N = X.shape[0]
    if proto_name == "skip5_d6":
        return X.reshape(N, 16, 12)
    if proto_name == "adj_d1":
        return X.reshape(N, 16, 13)
    if proto_name == "hybrid_full":
        # vstack([adj_d1 (16*13), skip3_d4 (16*12)]) aligned on leading excitation electrode ex_a=0..15
        x_adj = X[:, :208].reshape(N, 16, 13)
        x_s3 = X[:, 208:].reshape(N, 16, 12)
        return np.concatenate([x_adj, x_s3], axis=2)
    raise ValueError(f"Unsupported proto_name for CircCNN: {proto_name}")


def build_exact_ellipse_flip_fn(pairs_dict: Dict[str, np.ndarray], proto_name: str):
    """Build exact reflection permutations across x-axis (y->-y) and y-axis (x->-x) on ellipse.

    Note: on ellipse (a!=b), 180° shift (roll=8) and axis reflections are EXACT symmetries.
    We build index + sign maps directly from electrode angle geometry and assert correctness in main().
    """
    if proto_name == "skip5_d6":
        plist = [("skip5_d6", pairs_dict["skip5_d6"], 12, 0)]
    elif proto_name == "hybrid_full":
        plist = [
            ("adj_d1", pairs_dict["adj_d1"], 13, 0),
            ("skip3_d4", pairs_dict["skip3_d4"], 12, 13),
        ]
    else:
        raise ValueError(proto_name)

    def make_map(el_map: List[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        C_tot = sum(c for _, _, c, _ in plist)
        # maps flat (16*C_tot,) -> (16*C_tot,)
        idx = np.zeros((16, C_tot), dtype=np.int64)
        sgn = np.ones((16, C_tot), dtype=np.float64)
        for _, pairs, c_p, c_off in plist:
            lut = {(int(a), int(b), int(c), int(d)): k for k, (a, b, c, d) in enumerate(pairs)}
            for k, (a, b, c, d) in enumerate(pairs):
                e_i, c_i = divmod(k, c_p)
                ma, mb, mc, md = el_map[a], el_map[b], el_map[c], el_map[d]
                # Try canonical or flipped polarity
                if (ma, mb, mc, md) in lut:
                    src = lut[(ma, mb, mc, md)]
                    s = 1.0
                elif (mb, ma, mc, md) in lut:
                    src = lut[(mb, ma, mc, md)]
                    s = -1.0
                elif (ma, mb, md, mc) in lut:
                    src = lut[(ma, mb, md, mc)]
                    s = -1.0
                elif (mb, ma, md, mc) in lut:
                    src = lut[(mb, ma, md, mc)]
                    s = 1.0
                else:
                    raise KeyError(f"Mapped pair {(ma, mb, mc, md)} missing!")
                se, sc = divmod(src, c_p)
                idx[e_i, c_off + c_i] = se * C_tot + c_off + sc
                sgn[e_i, c_off + c_i] = s
        return idx, sgn, np.array(el_map)

    # Electrode l is at angle l * 22.5°:
    # reflect across x-axis (y->-y): l -> (-l) % 16
    # reflect across y-axis (x->-x): l -> (8 - l) % 16
    mx_idx, mx_sgn, _ = make_map([(-l) % 16 for l in range(16)])
    my_idx, my_sgn, _ = make_map([(8 - l) % 16 for l in range(16)])

    def aug_fn(Xb: np.ndarray, yb: np.ndarray, rng: np.random.Generator, prob: float):
        B, L, C = Xb.shape
        Xout = Xb.copy()
        for i in range(B):
            r = rng.random()
            if r < prob * 0.5:
                flat = Xout[i].reshape(-1)
                Xout[i] = flat[mx_idx] * mx_sgn
            elif r < prob:
                flat = Xout[i].reshape(-1)
                Xout[i] = flat[my_idx] * my_sgn
        return Xout, yb

    return aug_fn, (mx_idx, mx_sgn), (my_idx, my_sgn)


def recall_at_spec95(y_val: np.ndarray, s_val: np.ndarray, y_te: np.ndarray, s_te: np.ndarray, mask_te_pos: np.ndarray | None = None) -> Tuple[float, float, float]:
    """Select threshold strictly on val achieving Spec >= 0.95; evaluate test Recall & Spec."""
    neg_val = np.sort(s_val[y_val == 0])
    # Threshold such that >= 95% of neg_val are strictly <= thr
    idx = int(np.ceil(0.95 * len(neg_val))) - 1
    idx = int(np.clip(idx, 0, len(neg_val) - 1))
    thr = float(neg_val[idx])
    spec_te = float(np.mean(s_te[y_te == 0] <= thr))
    if mask_te_pos is None:
        rec_te = float(np.mean(s_te[y_te == 1] > thr))
    else:
        rec_te = float(np.mean(s_te[mask_te_pos] > thr))
    return rec_te, spec_te, thr


def roc_rec_at_fpr5(y_te: np.ndarray, s_te: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_te, s_te)
    ok = fpr <= 0.05
    return float(np.max(tpr[ok])) if np.any(ok) else 0.0


def generate_dataset(
    mesh: CEMMesh,
    fwd: CEMForward,
    s_bg: np.ndarray,
    protos: Dict[str, np.ndarray],
    proto_names: List[str],
    cx: np.ndarray,
    cy: np.ndarray,
    ri: np.ndarray,
    si: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    _, U_ref, _ = fwd.solve_basis(s_bg, Z0)
    V_ref = {pn: extract_voltages(U_ref, protos[pn]) for pn in proto_names}
    n = len(cx)
    dV = {pn: np.empty((n, len(protos[pn])), dtype=np.float64) for pn in proto_names}
    for k in range(n):
        sk = add_inclusion(s_bg, mesh, cx[k], cy[k], ri[k], si[k], region_mask=0)
        _, Uk, _ = fwd.solve_basis(sk, Z0)
        for pn in proto_names:
            dV[pn][k] = extract_voltages(Uk, protos[pn]) - V_ref[pn]
    return V_ref, dV


def run_step1(
    head_c: CEMMesh,
    fwd_c: CEMForward,
    s_bg_c: np.ndarray,
    roi_mask_c: np.ndarray,
    roi_xy_c: np.ndarray,
    protos: Dict[str, np.ndarray],
    V_ref_c: Dict[str, np.ndarray],
    V_ref_f: Dict[str, np.ndarray],
    dV_val: Dict[str, np.ndarray],
    val_xy: np.ndarray,
    dV_te: Dict[str, np.ndarray],
    te_xy: np.ndarray,
    te_si: np.ndarray,
    log,
):
    t0 = time.perf_counter()
    log("\n================ STEP 1: UNCLIPPED LAMBDA & NOSER DEPTH WEIGHTING ================")
    loc_protos = ["skip5_d6", "hybrid_full"]
    snrs = [50.0, 60.0]
    lam_unw_grid = [1.0, 10.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]
    lam_noser_grid = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]
    p_grid = [0.0, 0.25, 0.50, 0.75, 1.0]
    th_grid = [0.3, 0.4, 0.5, 0.6]

    phi_b, _, _ = fwd_c.solve_basis(s_bg_c, Z0)
    m_tum = te_si > 0.20

    lam_rows = []
    noser_rows = []
    winner_rows = []
    winners_cache = {}
    gcv_rows = []
    curve_lam_dense = np.logspace(-1, 5, 61)

    for pn in loc_protos:
        J_full = fwd_c.compute_jacobian(phi_b, protos[pn])
        J = J_full[:, roi_mask_c]
        vr_c = float(np.linalg.norm(V_ref_c[pn]))
        vr_f = float(np.linalg.norm(V_ref_f[pn]))

        # Precompute SVD for each NOSER exponent p
        svds = {p: build_weighted_tikh_svd(J, p=p) for p in p_grid}

        for snr_db in snrs:
            rng_n = np.random.default_rng(SEED + int(snr_db) * 100 + (0 if pn == "skip5_d6" else 17))
            dV_va_n = add_awgn(dV_val[pn], vr_c, snr_db, rng_n)
            dV_te_n = add_awgn(dV_te[pn], vr_f, snr_db, rng_n)

            # GCV & L-curve sanity check on unweighted SVD (p=0.0)
            U0, sv0, Vt0, sc0, tr0 = svds[0.0]
            gcv_lam, l_lam = gcv_and_lcurve(U0, sv0, tr0, dV_va_n, curve_lam_dense)
            gcv_rows.append({
                "protocol": pn, "snr_db": snr_db,
                "gcv_lam_rel_med": gcv_lam, "lcurve_lam_rel_med": l_lam,
            })

            # 1A: Unweighted unclipped lambda sweep (use fixed th=0.5 for curve comparability + val-tuned th for winner)
            for lr in lam_unw_grid:
                Rm = projector_from_svd(U0, sv0, Vt0, sc0, tr0, lr)
                ds_te = np.abs(Rm @ dV_te_n.T)
                pred_all = centroid_from_ds(ds_te, roi_xy_c, thresh_frac=0.5, power=2.0)
                m_all = eval_loc(pred_all, te_xy)
                m_tm = eval_loc(pred_all[m_tum], te_xy[m_tum])
                lam_rows.append({
                    "protocol": pn, "snr_db": snr_db, "lam_rel": lr, "th": 0.5,
                    **m_all,
                    "tumor_pe_r_mean": m_tm["pe_r_mean"],
                    "tumor_pe_r_median": m_tm["pe_r_median"],
                    "tumor_s8_acc": m_tm["s8_acc"],
                    "tumor_r_bias_slope": m_tm["r_bias_slope"],
                })

            # 1B: NOSER depth-weighted Tikhonov sweep (p in [0..1])
            best_p0 = None
            best_ppos = None
            for p in p_grid:
                U, sv, Vt, sc, tr_m = svds[p]
                best_val_err = 1e9
                best_cfg = (10.0, 0.5)
                best_R = None
                for lr in lam_noser_grid:
                    Rm = projector_from_svd(U, sv, Vt, sc, tr_m, lr)
                    ds_va = np.abs(Rm @ dV_va_n.T)
                    for th in th_grid:
                        pv = centroid_from_ds(ds_va, roi_xy_c, thresh_frac=th, power=2.0)
                        ev = float(np.mean(np.linalg.norm(pv - val_xy, axis=1)))
                        if ev < best_val_err:
                            best_val_err = ev
                            best_cfg = (lr, th)
                            best_R = Rm
                lr_b, th_b = best_cfg
                ds_te = np.abs(best_R @ dV_te_n.T)
                pred_te = centroid_from_ds(ds_te, roi_xy_c, thresh_frac=th_b, power=2.0)
                m_all = eval_loc(pred_te, te_xy)
                m_tm = eval_loc(pred_te[m_tum], te_xy[m_tum])
                row = {
                    "protocol": pn, "snr_db": snr_db, "p": p,
                    "lam_rel_val": lr_b, "th_val": th_b, "val_pe_r": best_val_err,
                    **m_all,
                    "tumor_pe_r_mean": m_tm["pe_r_mean"],
                    "tumor_pe_r_median": m_tm["pe_r_median"],
                    "tumor_ang_med_deg": m_tm["ang_med_deg"],
                    "tumor_abs_dr_med": m_tm["abs_dr_med"],
                    "tumor_s8_acc": m_tm["s8_acc"],
                    "tumor_r_bias_slope": m_tm["r_bias_slope"],
                }
                noser_rows.append(row)

                if p == 0.0:
                    best_p0 = (row, best_R, dV_te_n, dV_va_n)
                else:
                    if best_ppos is None or best_val_err < best_ppos[0]["val_pe_r"]:
                        best_ppos = (row, best_R, dV_te_n, dV_va_n)

            winners_cache[(pn, snr_db)] = {
                "p0": {"row": best_p0[0], "R": best_p0[1]},
                "ppos": {"row": best_ppos[0], "R": best_ppos[1]},
                "dV_te_n": best_p0[2],
                "dV_va_n": best_p0[3],
                "vr_c": vr_c,
                "vr_f": vr_f,
            }
            for tag, pack in [("p=0_unweighted", best_p0[0]), ("best_p>0_NOSER", best_ppos[0])]:
                winner_rows.append({"tag": tag, **pack})

    df_lam = pd.DataFrame(lam_rows)
    df_noser = pd.DataFrame(noser_rows)
    df_win = pd.DataFrame(winner_rows)
    df_gcv = pd.DataFrame(gcv_rows)

    df_lam.to_csv(RES_DIR / "exp1a_lambda_sweep.csv", index=False)
    df_noser.to_csv(RES_DIR / "exp1b_noser_sweep.csv", index=False)
    df_win.to_csv(RES_DIR / "exp1c_step1_winners.csv", index=False)
    df_gcv.to_csv(RES_DIR / "exp1d_gcv_lcurve.csv", index=False)

    log("\n--- 1A. GCV & L-curve Sanity Check (unweighted p=0, head_coarse val n=200) ---")
    log(df_gcv.to_string(index=False))
    log("\n--- 1B. Unclipped Lambda Sweep @ 60 dB (th=0.50, skip5_d6 & hybrid_full) ---")
    sub_l = df_lam[df_lam["snr_db"] == 60.0]
    log(sub_l[["protocol", "lam_rel", "pe_r_mean", "pe_r_median", "ang_med_deg", "s8_acc", "r_bias_slope", "tumor_pe_r_mean", "tumor_s8_acc"]].to_string(index=False))
    log("\n--- 1C. NOSER Depth Weighting Summary (val-selected lambda & th, head_fine n=300) ---")
    log(df_noser[["protocol", "snr_db", "p", "lam_rel_val", "th_val", "pe_r_mean", "pe_r_median", "ang_med_deg", "abs_dr_med", "r_bias_slope", "s8_acc", "pe_r_deep", "pe_r_mid", "pe_r_shallow", "tumor_pe_r_mean", "tumor_r_bias_slope", "tumor_s8_acc"]].to_string(index=False))
    log(f"Step 1 finished in {time.perf_counter() - t0:.2f} s")
    return winners_cache, df_lam, df_noser, df_win, df_gcv


def run_step2(
    head_c: CEMMesh,
    fwd_c: CEMForward,
    s_bg_c: np.ndarray,
    roi_mask_c: np.ndarray,
    roi_xy_c: np.ndarray,
    protos: Dict[str, np.ndarray],
    V_ref_c: Dict[str, np.ndarray],
    V_ref_f: Dict[str, np.ndarray],
    dV_tr_anom: Dict[str, np.ndarray],
    dV_val_anom: Dict[str, np.ndarray],
    dV_te_anom: Dict[str, np.ndarray],
    te_xy: np.ndarray,
    te_si: np.ndarray,
    winners_cache: Dict,
    log,
):
    t0 = time.perf_counter()
    log("\n================ STEP 2: <= 24 KiB COMPRESSION (TinyGN + CircCNN_tiny) ================")
    m_tum = te_si > 0.20

    # 2A. Train CircCNN_tiny binary detector on skip5_d6 (C=12) and hybrid_full (C=25)
    cnn_rows = []
    cnn_roc_cache = {}
    cnn_bytes_map = {}

    n_tr_a = len(dV_tr_anom["skip5_d6"])  # 400 anom + 400 norm = 800
    n_va_a = len(dV_val_anom["skip5_d6"]) # 100 anom + 100 norm = 200
    n_te_a = len(dV_te_anom["skip5_d6"])  # 200 anom + 200 norm = 400

    for pn in ["skip5_d6", "hybrid_full"]:
        vr_c = float(np.linalg.norm(V_ref_c[pn]))
        vr_f = float(np.linalg.norm(V_ref_f[pn]))
        C_in = 12 if pn == "skip5_d6" else 25

        # Clean normalized inputs
        Xa_tr = dV_tr_anom[pn] / vr_c
        Xn_tr = np.zeros_like(Xa_tr)
        X_tr_clean = np.vstack([Xn_tr, Xa_tr])
        y_tr = np.concatenate([np.zeros(n_tr_a, dtype=int), np.ones(n_tr_a, dtype=int)])

        Xa_va = dV_val_anom[pn] / vr_c
        Xn_va = np.zeros_like(Xa_va)
        X_va_clean = np.vstack([Xn_va, Xa_va])
        y_va = np.concatenate([np.zeros(n_va_a, dtype=int), np.ones(n_va_a, dtype=int)])

        Xa_te = dV_te_anom[pn] / vr_f
        Xn_te = np.zeros_like(Xa_te)
        X_te_clean = np.vstack([Xn_te, Xa_te])
        y_te = np.concatenate([np.zeros(n_te_a, dtype=int), np.ones(n_te_a, dtype=int)])
        m_te_tum = np.zeros(len(y_te), dtype=bool)
        m_te_tum[n_te_a:] = m_tum[:n_te_a]

        # Regime B: SNR uniform in [40, 65] dB for train
        rng_aug = np.random.default_rng(SEED + (11 if pn == "skip5_d6" else 29))
        snr_tr_vec = rng_aug.uniform(40.0, 65.0, size=len(y_tr))
        X_tr_n = add_awgn_per_sample(X_tr_clean, 1.0, snr_tr_vec, rng_aug)
        # Mixed val for checkpoint selection (45-65 dB)
        snr_va_mix = rng_aug.uniform(45.0, 65.0, size=len(y_va))
        X_va_mix = add_awgn_per_sample(X_va_clean, 1.0, snr_va_mix, rng_aug)

        # Build & verify exact ellipse-preserving flip augmentation
        aug_fn, (mx_i, mx_s), (my_i, my_s) = build_exact_ellipse_flip_fn(protos, pn)
        # Quick numerical check on head_coarse using mirror-reflected inclusion!
        rng_chk = np.random.default_rng(999)
        cx_chk, cy_chk = 0.032, 0.018
        s_a = add_inclusion(s_bg_c, head_c, cx_chk, cy_chk, 0.012, SIGMA_TUMOR, region_mask=0)
        s_mx = add_inclusion(s_bg_c, head_c, cx_chk, -cy_chk, 0.012, SIGMA_TUMOR, region_mask=0)
        s_my = add_inclusion(s_bg_c, head_c, -cx_chk, cy_chk, 0.012, SIGMA_TUMOR, region_mask=0)
        _, Ua, _ = fwd_c.solve_basis(s_a, Z0)
        _, Umx, _ = fwd_c.solve_basis(s_mx, Z0)
        _, Umy, _ = fwd_c.solve_basis(s_my, Z0)
        va = (extract_voltages(Ua, protos[pn]) - V_ref_c[pn]) / vr_c
        vmx = (extract_voltages(Umx, protos[pn]) - V_ref_c[pn]) / vr_c
        vmy = (extract_voltages(Umy, protos[pn]) - V_ref_c[pn]) / vr_c
        va_t = reshape_for_circcnn(va[None, :], pn)[0]
        vmx_t = reshape_for_circcnn(vmx[None, :], pn)[0]
        vmy_t = reshape_for_circcnn(vmy[None, :], pn)[0]
        err_mx = float(np.max(np.abs(va_t.reshape(-1)[mx_i] * mx_s - vmx_t)))
        err_my = float(np.max(np.abs(va_t.reshape(-1)[my_i] * my_s - vmy_t)))
        log(f"  Verified ellipse flip symmetry ({pn}): err_mx={err_mx:.3e}, err_my={err_my:.3e}")

        # Disable random 22.5° cyclic shifts on ellipse during training? No: allow 180° roll + exact flips,
        # OR check if standard ring shifts help generalization across the ellipse!
        # Let's train with aug_shift_prob=0.25 (small shift aug) + aug_flip_prob=0.50 (exact mirror flips).
        net = TinyCircular1DCNN(C_in=C_in, task="binary", H1=12, H2=12, Hh=12, k=3, seed=SEED)
        fp = net.footprint()
        cnn_bytes_map[pn] = fp
        tc = time.perf_counter()
        Xtr_t = reshape_for_circcnn(X_tr_n, pn)
        Xva_mix_t = reshape_for_circcnn(X_va_mix, pn)
        net.fit(
            Xtr_t, y_tr, Xva_mix_t, y_va,
            epochs=90, batch_size=64, lr=4e-3, weight_decay=2e-4,
            seed=SEED, aug_flip_fn=aug_fn, aug_shift_prob=0.35, aug_flip_prob=0.5,
        )
        t_train = time.perf_counter() - tc
        qparams = net.quantize_int8()
        log(f"  Trained CircCNN_tiny({pn}, C={C_in}) in {t_train:.2f} s | est_int8={fp['est_int8_bytes']} B | MACs={fp['macs_binary']}")

        for snr_db in [50.0, 60.0]:
            rng_e = np.random.default_rng(SEED + 5000 + int(snr_db) * 13 + (0 if pn == "skip5_d6" else 7))
            X_va_e = add_awgn(X_va_clean, 1.0, snr_db, rng_e)
            X_te_e = add_awgn(X_te_clean, 1.0, snr_db, rng_e)

            # F0_norm scalar detector baseline: ||dV||_2 / ||U_ref||_2
            s_va_f0 = np.linalg.norm(X_va_e, axis=1)
            s_te_f0 = np.linalg.norm(X_te_e, axis=1)
            auc_f0 = float(roc_auc_score(y_te, s_te_f0))
            auc_f0_tum = float(roc_auc_score(np.concatenate([np.zeros(n_te_a), np.ones(int(np.sum(m_te_tum)))]), np.concatenate([s_te_f0[:n_te_a], s_te_f0[m_te_tum]])))
            rec_f0, spec_f0, _ = recall_at_spec95(y_va, s_va_f0, y_te, s_te_f0)
            rec_f0_tum, _, _ = recall_at_spec95(y_va, s_va_f0, y_te, s_te_f0, mask_te_pos=m_te_tum)
            cnn_rows.append({
                "protocol": pn, "snr_db": snr_db, "model": "F0_norm", "est_int8_bytes": 4, "macs": len(protos[pn]),
                "cpu_ms_frame": 0.002,
                "auroc": auc_f0, "auroc_tumor": auc_f0_tum,
                "rec_at_val_spec95": rec_f0, "spec_achieved": spec_f0, "tumor_rec_at_val_spec95": rec_f0_tum,
                "rec_at_fpr5_roc": roc_rec_at_fpr5(y_te, s_te_f0),
            })

            # CircCNN_tiny fp32
            Xva_et = reshape_for_circcnn(X_va_e, pn)
            Xte_et = reshape_for_circcnn(X_te_e, pn)
            s_va_fp = net.predict_proba(Xva_et)
            t_inf = time.perf_counter()
            s_te_fp = net.predict_proba(Xte_et)
            ms_fp = 1e3 * (time.perf_counter() - t_inf) / len(y_te)
            auc_fp = float(roc_auc_score(y_te, s_te_fp))
            auc_fp_tum = float(roc_auc_score(np.concatenate([np.zeros(n_te_a), np.ones(int(np.sum(m_te_tum)))]), np.concatenate([s_te_fp[:n_te_a], s_te_fp[m_te_tum]])))
            rec_fp, spec_fp, _ = recall_at_spec95(y_va, s_va_fp, y_te, s_te_fp)
            rec_fp_tum, _, _ = recall_at_spec95(y_va, s_va_fp, y_te, s_te_fp, mask_te_pos=m_te_tum)
            cnn_rows.append({
                "protocol": pn, "snr_db": snr_db, "model": "CircCNN_tiny_fp32", "est_int8_bytes": fp["flash_fp32_bytes"], "macs": fp["macs_binary"],
                "cpu_ms_frame": ms_fp,
                "auroc": auc_fp, "auroc_tumor": auc_fp_tum,
                "rec_at_val_spec95": rec_fp, "spec_achieved": spec_fp, "tumor_rec_at_val_spec95": rec_fp_tum,
                "rec_at_fpr5_roc": roc_rec_at_fpr5(y_te, s_te_fp),
            })

            # CircCNN_tiny int8_sim
            s_va_q = net.predict_proba_int8_sim(Xva_et, qparams)
            t_inf = time.perf_counter()
            s_te_q = net.predict_proba_int8_sim(Xte_et, qparams)
            ms_q = 1e3 * (time.perf_counter() - t_inf) / len(y_te)
            auc_q = float(roc_auc_score(y_te, s_te_q))
            auc_q_tum = float(roc_auc_score(np.concatenate([np.zeros(n_te_a), np.ones(int(np.sum(m_te_tum)))]), np.concatenate([s_te_q[:n_te_a], s_te_q[m_te_tum]])))
            rec_q, spec_q, _ = recall_at_spec95(y_va, s_va_q, y_te, s_te_q)
            rec_q_tum, _, _ = recall_at_spec95(y_va, s_va_q, y_te, s_te_q, mask_te_pos=m_te_tum)
            cnn_rows.append({
                "protocol": pn, "snr_db": snr_db, "model": "CircCNN_tiny_int8_sim", "est_int8_bytes": fp["est_int8_bytes"], "macs": fp["macs_binary"],
                "cpu_ms_frame": ms_q,
                "auroc": auc_q, "auroc_tumor": auc_q_tum,
                "rec_at_val_spec95": rec_q, "spec_achieved": spec_q, "tumor_rec_at_val_spec95": rec_q_tum,
                "rec_at_fpr5_roc": roc_rec_at_fpr5(y_te, s_te_q),
            })

            # Cache ROC points for plotting
            fpr_q, tpr_q, _ = roc_curve(y_te, s_te_q)
            fpr_0, tpr_0, _ = roc_curve(y_te, s_te_f0)
            cnn_roc_cache[f"{pn}_{int(snr_db)}db"] = {
                "cnn_fpr": fpr_q[::max(1, len(fpr_q)//80)].tolist() + [1.0],
                "cnn_tpr": tpr_q[::max(1, len(tpr_q)//80)].tolist() + [1.0],
                "cnn_auc": auc_q,
                "f0_fpr": fpr_0[::max(1, len(fpr_0)//80)].tolist() + [1.0],
                "f0_tpr": tpr_0[::max(1, len(tpr_0)//80)].tolist() + [1.0],
                "f0_auc": auc_f0,
            }

    df_cnn = pd.DataFrame(cnn_rows)
    df_cnn.to_csv(RES_DIR / "exp2a_circcnn_binary.csv", index=False)
    (RES_DIR / "exp2a_roc_cache.json").write_text(json.dumps(cnn_roc_cache))
    log("\n--- 2A. CircCNN_tiny Binary Detector (head_coarse -> head_fine, n_test=400) ---")
    log(df_cnn[["protocol", "snr_db", "model", "est_int8_bytes", "macs", "auroc", "auroc_tumor", "rec_at_val_spec95", "spec_achieved", "tumor_rec_at_val_spec95"]].to_string(index=False))

    # 2B. TinyGN compression sweep (polar ROI grid + SVD + int8_sim)
    grid_specs = [(48, 3, 16), (64, 4, 16), (96, 6, 16), (128, 8, 16)]
    svd_ranks_grid = [4, 8, 12, 16, 24]
    svd_ranks_full = [4, 8, 12, 16]
    projectors = {G: build_polar_grid_projector(head_c, roi_mask_c, r_brain=0.72, n_r=nr, n_th=nth) for G, nr, nth in grid_specs}

    comp_rows = []
    for pn in ["skip5_d6", "hybrid_full"]:
        cnn_b = cnn_bytes_map[pn]["est_int8_bytes"]
        cnn_m = cnn_bytes_map[pn]["macs_binary"]
        # Use winning 60 dB operators (both p=0 and best p>0) and evaluate at 60 dB and 50 dB!
        w60 = winners_cache[(pn, 60.0)]
        for variant in ["p0", "ppos"]:
            R_full = w60[variant]["R"]  # (N_roi, M)
            p_val = w60[variant]["row"]["p"]
            th_val = w60[variant]["row"]["th_val"]
            lam_val = w60[variant]["row"]["lam_rel_val"]
            N_roi, M = R_full.shape

            for snr_db in [60.0, 50.0]:
                dV_te_n = winners_cache[(pn, snr_db)]["dV_te_n"]
                # Uncompressed fp32 reference
                ds_ref = np.abs(R_full @ dV_te_n.T)
                pr_ref = centroid_from_ds(ds_ref, roi_xy_c, thresh_frac=th_val, power=2.0)
                m_ref = eval_loc(pr_ref, te_xy)
                mt_ref = eval_loc(pr_ref[m_tum], te_xy[m_tum])
                full_fp32_b = N_roi * M * 4 + 8 * N_roi
                comp_rows.append({
                    "protocol": pn, "variant": f"{variant}(p={p_val:.2f})", "snr_db": snr_db,
                    "method": "full_fp32_ref", "G": N_roi, "k": 0, "lam_rel": lam_val, "th": th_val,
                    "tinygn_bytes": full_fp32_b, "circcnn_bytes": cnn_b, "combined_bytes": full_fp32_b + cnn_b,
                    "fits_24kib": (full_fp32_b + cnn_b) <= 24576,
                    "tinygn_macs": N_roi * M, "combined_macs": N_roi * M + cnn_m, "cpu_ms_frame": float("nan"),
                    "pe_r_mean": m_ref["pe_r_mean"], "pe_r_median": m_ref["pe_r_median"], "s8_acc": m_ref["s8_acc"],
                    "r_bias_slope": m_ref["r_bias_slope"], "tumor_pe_r_mean": mt_ref["pe_r_mean"], "tumor_s8_acc": mt_ref["s8_acc"],
                })

                # Direct full-brain SVD int8_sim
                Uf_all, Sf_all, Vtf_all = np.linalg.svd(R_full, full_matrices=False)
                for k in svd_ranks_full:
                    sq = np.sqrt(Sf_all[:k])
                    U_f = Uf_all[:, :k] * sq[None, :]
                    V_f = sq[:, None] * Vtf_all[:k, :]
                    pr_s, ms_s, b_s = eval_svd_int8_sim(U_f, V_f, dV_te_n, roi_xy_c, th=th_val, power=2.0)
                    ms = eval_loc(pr_s, te_xy)
                    mts = eval_loc(pr_s[m_tum], te_xy[m_tum])
                    comb_b = b_s["total_bytes"] + cnn_b
                    comp_rows.append({
                        "protocol": pn, "variant": f"{variant}(p={p_val:.2f})", "snr_db": snr_db,
                        "method": f"full_svd_k{k}_int8", "G": N_roi, "k": k, "lam_rel": lam_val, "th": th_val,
                        "tinygn_bytes": b_s["total_bytes"], "circcnn_bytes": cnn_b, "combined_bytes": comb_b,
                        "fits_24kib": comb_b <= 24576,
                        "tinygn_macs": b_s["macs"], "combined_macs": b_s["macs"] + cnn_m, "cpu_ms_frame": ms_s,
                        "pe_r_mean": ms["pe_r_mean"], "pe_r_median": ms["pe_r_median"], "s8_acc": ms["s8_acc"],
                        "r_bias_slope": ms["r_bias_slope"], "tumor_pe_r_mean": mts["pe_r_mean"], "tumor_s8_acc": mts["s8_acc"],
                    })

                # Coarse polar ROI grid (fp32 check + direct int8 + SVD int8)
                for G, nr, nth in grid_specs:
                    P, xy_g = projectors[G]
                    R_grid = P @ R_full
                    if snr_db == 60.0 and G in (64, 128):
                        ds_g = np.abs(R_grid @ dV_te_n.T)
                        pr_g = centroid_from_ds(ds_g, xy_g, thresh_frac=th_val, power=2.0)
                        mg = eval_loc(pr_g, te_xy)
                        mtg = eval_loc(pr_g[m_tum], te_xy[m_tum])
                        g_fp32_b = G * M * 4 + 8 * G
                        comp_rows.append({
                            "protocol": pn, "variant": f"{variant}(p={p_val:.2f})", "snr_db": snr_db,
                            "method": f"grid{G}_fp32", "G": G, "k": 0, "lam_rel": lam_val, "th": th_val,
                            "tinygn_bytes": g_fp32_b, "circcnn_bytes": cnn_b, "combined_bytes": g_fp32_b + cnn_b,
                            "fits_24kib": (g_fp32_b + cnn_b) <= 24576,
                            "tinygn_macs": G * M, "combined_macs": G * M + cnn_m, "cpu_ms_frame": float("nan"),
                            "pe_r_mean": mg["pe_r_mean"], "pe_r_median": mg["pe_r_median"], "s8_acc": mg["s8_acc"],
                            "r_bias_slope": mg["r_bias_slope"], "tumor_pe_r_mean": mtg["pe_r_mean"], "tumor_s8_acc": mtg["s8_acc"],
                        })

                    # Direct grid int8
                    pr_d, ms_d, b_d = eval_direct_int8_sim(R_grid, dV_te_n, xy_g, th=th_val, power=2.0)
                    md = eval_loc(pr_d, te_xy)
                    mtd = eval_loc(pr_d[m_tum], te_xy[m_tum])
                    comb_b = b_d["total_bytes"] + cnn_b
                    comp_rows.append({
                        "protocol": pn, "variant": f"{variant}(p={p_val:.2f})", "snr_db": snr_db,
                        "method": f"grid{G}_direct_int8", "G": G, "k": 0, "lam_rel": lam_val, "th": th_val,
                        "tinygn_bytes": b_d["total_bytes"], "circcnn_bytes": cnn_b, "combined_bytes": comb_b,
                        "fits_24kib": comb_b <= 24576,
                        "tinygn_macs": b_d["macs"], "combined_macs": b_d["macs"] + cnn_m, "cpu_ms_frame": ms_d,
                        "pe_r_mean": md["pe_r_mean"], "pe_r_median": md["pe_r_median"], "s8_acc": md["s8_acc"],
                        "r_bias_slope": md["r_bias_slope"], "tumor_pe_r_mean": mtd["pe_r_mean"], "tumor_s8_acc": mtd["s8_acc"],
                    })

                    # Grid + SVD int8
                    Ug, Sg, Vtg = np.linalg.svd(R_grid, full_matrices=False)
                    for k in svd_ranks_grid:
                        if k > min(G, M):
                            continue
                        sq = np.sqrt(Sg[:k])
                        U_f = Ug[:, :k] * sq[None, :]
                        V_f = sq[:, None] * Vtg[:k, :]
                        pr_k, ms_k, b_k = eval_svd_int8_sim(U_f, V_f, dV_te_n, xy_g, th=th_val, power=2.0)
                        mk = eval_loc(pr_k, te_xy)
                        mtk = eval_loc(pr_k[m_tum], te_xy[m_tum])
                        comb_b = b_k["total_bytes"] + cnn_b
                        comp_rows.append({
                            "protocol": pn, "variant": f"{variant}(p={p_val:.2f})", "snr_db": snr_db,
                            "method": f"grid{G}_svd_k{k}_int8", "G": G, "k": k, "lam_rel": lam_val, "th": th_val,
                            "tinygn_bytes": b_k["total_bytes"], "circcnn_bytes": cnn_b, "combined_bytes": comb_b,
                            "fits_24kib": comb_b <= 24576,
                            "tinygn_macs": b_k["macs"], "combined_macs": b_k["macs"] + cnn_m, "cpu_ms_frame": ms_k,
                            "pe_r_mean": mk["pe_r_mean"], "pe_r_median": mk["pe_r_median"], "s8_acc": mk["s8_acc"],
                            "r_bias_slope": mk["r_bias_slope"], "tumor_pe_r_mean": mtk["pe_r_mean"], "tumor_s8_acc": mtk["s8_acc"],
                        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(RES_DIR / "exp2b_tinygn_pareto.csv", index=False)

    log("\n--- 2B. Top <= 24 KiB Combined Pareto Candidates @ 60 dB (sorted by PE/R) ---")
    sub_p = df_comp[(df_comp["snr_db"] == 60.0) & (df_comp["fits_24kib"]) & (df_comp["method"].str.contains("int8"))].sort_values("pe_r_mean").head(14)
    log(sub_p[["protocol", "variant", "method", "tinygn_bytes", "circcnn_bytes", "combined_bytes", "combined_macs", "pe_r_mean", "s8_acc", "r_bias_slope", "tumor_pe_r_mean", "cpu_ms_frame"]].to_string(index=False))

    log("\n--- 2C. Direct Grid vs Ref @ 60 dB (skip5_d6 & hybrid_full, check hybrid_full 24 KiB fit) ---")
    sub_h = df_comp[(df_comp["snr_db"] == 60.0) & (df_comp["method"].isin(["full_fp32_ref", "grid64_direct_int8", "grid96_direct_int8", "grid128_direct_int8", "grid96_svd_k12_int8", "grid128_svd_k12_int8", "grid128_svd_k16_int8", "full_svd_k8_int8"]))]
    log(sub_h[["protocol", "variant", "method", "combined_bytes", "fits_24kib", "combined_macs", "pe_r_mean", "s8_acc", "tumor_pe_r_mean"]].to_string(index=False))
    log(f"Step 2 finished in {time.perf_counter() - t0:.2f} s")
    return df_cnn, df_comp


def run_step3(
    thick_c: CEMMesh,
    thick_f: CEMMesh,
    protos: Dict[str, np.ndarray],
    V_ref_tc: Dict[str, np.ndarray],
    V_ref_tf: Dict[str, np.ndarray],
    dV_val_tc: Dict[str, np.ndarray],
    val_xy_tc: np.ndarray,
    dV_te_tf: Dict[str, np.ndarray],
    te_xy_tf: np.ndarray,
    te_si_tf: np.ndarray,
    log,
):
    t0 = time.perf_counter()
    log("\n================ STEP 3: SCALP THICKNESS & JOINT JITTER+CONTACT STRESS ================")
    thin_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    thin_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.79, r_csf=0.83, r_skull=0.92)
    fwd_tc = CEMForward(thick_c)
    fwd_nc = CEMForward(thin_c)
    fwd_nf = CEMForward(thin_f)
    s_tc = head_conductivity(thick_c, "4layer")
    s_nc = head_conductivity(thin_c, "4layer")
    s_nf = head_conductivity(thin_f, "4layer")

    # 3A. Attenuation comparison (10 mm inclusion, 4 cardinal angles)
    atten_protos = ["adj_d1", "skip3_d4", "skip5_d6", "opp_unique"]
    depths = [("deep", 0.20), ("mid", 0.40), ("shallow", 0.56)]
    angles = [0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi]
    kinds = [("tumor", SIGMA_TUMOR), ("edema", SIGMA_EDEMA)]

    atten_rows = []
    for tag, mesh, fwd, s_bg, scalp_mm in [
        ("thick_12.2-14.3mm", thick_c, fwd_tc, s_tc, "12.15-14.25"),
        ("thin_6.5-7.6mm", thin_c, fwd_nc, s_nc, "6.48-7.60"),
    ]:
        _, U_ref, _ = fwd.solve_basis(s_bg, Z0)
        vr_map = {pn: extract_voltages(U_ref, protos[pn]) for pn in atten_protos}
        for kind_name, sig_inc in kinds:
            for d_name, rn in depths:
                rel_by_p = {pn: [] for pn in atten_protos}
                abs_by_p = {pn: [] for pn in atten_protos}
                for th in angles:
                    cx = rn * mesh.a * np.cos(th)
                    cy = rn * mesh.b * np.sin(th)
                    s_inc = add_inclusion(s_bg, mesh, cx, cy, r_inc=0.010, sigma_inc=sig_inc, region_mask=0)
                    _, Ui, _ = fwd.solve_basis(s_inc, Z0)
                    for pn in atten_protos:
                        vi = extract_voltages(Ui, protos[pn])
                        vr = vr_map[pn]
                        rel_by_p[pn].append(100.0 * float(np.linalg.norm(vi - vr) / np.linalg.norm(vr)))
                        abs_by_p[pn].append(float(np.linalg.norm(vi - vr)))
                for pn in atten_protos:
                    mpct = float(np.mean(rel_by_p[pn]))
                    atten_rows.append({
                        "scalp": tag, "scalp_mm": scalp_mm, "kind": kind_name, "depth": d_name, "r_norm": rn,
                        "protocol": pn, "u_ref_norm": float(np.linalg.norm(vr_map[pn])),
                        "rel_shift_pct": mpct, "dv_abs_norm": float(np.mean(abs_by_p[pn])),
                        "margin_50db_db": float(20.0 * np.log10(mpct / 0.316227766)),
                        "margin_60db_db": float(20.0 * np.log10(mpct / 0.100000000)),
                    })

    df_scalp = pd.DataFrame(atten_rows)
    df_scalp.to_csv(RES_DIR / "exp3a_scalp_thickness_atten.csv", index=False)
    log("\n--- 3A. Thick vs Thin Scalp Attenuation (mid r=0.40, 10 mm inclusion) ---")
    sub_s = df_scalp[df_scalp["depth"] == "mid"]
    log(sub_s[["scalp", "kind", "protocol", "u_ref_norm", "rel_shift_pct", "dv_abs_norm", "margin_50db_db", "margin_60db_db"]].to_string(index=False))

    # 3B. Localization comparison (thick vs thin, n_val=200 -> n_test=200, matched r_center_max=0.56)
    loc_protos = ["skip5_d6", "hybrid_full"]
    n_te_cmp = 200
    # Generate thin val=200 & test=200 using SAME random draws inside r_center_max=0.56
    rng_tv = np.random.default_rng(SEED + 300)
    rng_tt = np.random.default_rng(SEED + 1300)
    va_cx, va_cy, va_ri, va_si = sample_brain_anomalies(rng_tv, thin_c, 200, r_brain_max=0.72, r_center_max=0.56)
    te_cx, te_cy, te_ri, te_si = sample_brain_anomalies(rng_tt, thin_f, n_te_cmp, r_brain_max=0.72, r_center_max=0.56)
    val_xy_n = np.stack([va_cx / thin_c.a, va_cy / thin_c.b], axis=1)
    te_xy_n = np.stack([te_cx / thin_f.a, te_cy / thin_f.b], axis=1)
    V_ref_nc, dV_val_nc = generate_dataset(thin_c, fwd_nc, s_nc, protos, loc_protos, va_cx, va_cy, va_ri, va_si)
    V_ref_nf, dV_te_nf = generate_dataset(thin_f, fwd_nf, s_nf, protos, loc_protos, te_cx, te_cy, te_ri, te_si)

    lam_grid = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0]
    th_grid = [0.3, 0.4, 0.5, 0.6]
    sloc_rows = []
    for tag, mesh_c, fwd_m, s_bg, vr_c_map, vr_f_map, dv_va_map, v_xy, dv_te_map, t_xy, t_si in [
        ("thick_12.2-14.3mm", thick_c, fwd_tc, s_tc, V_ref_tc, V_ref_tf, dV_val_tc, val_xy_tc, {k: v[:n_te_cmp] for k, v in dV_te_tf.items()}, te_xy_tf[:n_te_cmp], te_si_tf[:n_te_cmp]),
        ("thin_6.5-7.6mm", thin_c, fwd_nc, s_nc, V_ref_nc, V_ref_nf, dV_val_nc, val_xy_n, dV_te_nf, te_xy_n, te_si),
    ]:
        roi_m = mesh_c.tri_region == 0
        roi_xy = np.stack([mesh_c.tri_centroid[roi_m, 0] / mesh_c.a, mesh_c.tri_centroid[roi_m, 1] / mesh_c.b], axis=1)
        phi_b, _, _ = fwd_m.solve_basis(s_bg, Z0)
        m_tm = t_si > 0.20
        for pn in loc_protos:
            J = fwd_m.compute_jacobian(phi_b, protos[pn])[:, roi_m]
            vr_c = float(np.linalg.norm(vr_c_map[pn]))
            vr_f = float(np.linalg.norm(vr_f_map[pn]))
            svd_p0 = build_weighted_tikh_svd(J, p=0.0)
            svd_p5 = build_weighted_tikh_svd(J, p=0.5)
            for snr_db in [50.0, 60.0]:
                rng_n = np.random.default_rng(SEED + 777 + int(snr_db) + (0 if pn == "skip5_d6" else 9))
                dv_va_n = add_awgn(dv_va_map[pn], vr_c, snr_db, rng_n)
                dv_te_n = add_awgn(dv_te_map[pn], vr_f, snr_db, rng_n)
                for p_lbl, svd_t in [("p=0.0", svd_p0), ("p=0.5", svd_p5)]:
                    U, sv, Vt, sc, tr_m = svd_t
                    best_e, best_cfg, best_R = 1e9, (50.0, 0.5), None
                    for lr in lam_grid:
                        Rm = projector_from_svd(U, sv, Vt, sc, tr_m, lr)
                        ds_va = np.abs(Rm @ dv_va_n.T)
                        for th in th_grid:
                            pv = centroid_from_ds(ds_va, roi_xy, thresh_frac=th, power=2.0)
                            ev = float(np.mean(np.linalg.norm(pv - v_xy, axis=1)))
                            if ev < best_e:
                                best_e, best_cfg, best_R = ev, (lr, th), Rm
                    lr_b, th_b = best_cfg
                    pr = centroid_from_ds(np.abs(best_R @ dv_te_n.T), roi_xy, thresh_frac=th_b, power=2.0)
                    ma = eval_loc(pr, t_xy)
                    mt = eval_loc(pr[m_tm], t_xy[m_tm])
                    sloc_rows.append({
                        "scalp": tag, "protocol": pn, "snr_db": snr_db, "weight": p_lbl,
                        "lam_rel": lr_b, "th": th_b,
                        "pe_r_mean": ma["pe_r_mean"], "pe_r_median": ma["pe_r_median"], "s8_acc": ma["s8_acc"],
                        "r_bias_slope": ma["r_bias_slope"], "tumor_pe_r_mean": mt["pe_r_mean"], "tumor_s8_acc": mt["s8_acc"],
                    })

    df_sloc = pd.DataFrame(sloc_rows)
    df_sloc.to_csv(RES_DIR / "exp3b_scalp_thickness_loc.csv", index=False)
    log("\n--- 3B. Thick vs Thin Scalp Localization (head_coarse -> head_fine, n_test=200) ---")
    log(df_sloc.to_string(index=False))

    # 3C. Joint elastic-belt jitter + 1-el 5x loose contact stress test (thick 4-layer, n=40)
    log("\n--- 3C. Joint Belt Jitter + 1-el 5x Loose Contact Stress Test (n=40/cell) ---")
    n_rep = 40
    rng_j = np.random.default_rng(SEED + 9999)
    j_protos = ["adj_d1", "skip5_d6"]
    _, U_nom, _ = fwd_tc.solve_basis(s_tc, Z0)
    V_nom = {pn: extract_voltages(U_nom, protos[pn]) for pn in j_protos}

    # Tumor reference shift (mid r=0.40, 10 mm) from 3A
    tum_mid_ref = {
        pn: float(df_scalp[(df_scalp["scalp"] == "thick_12.2-14.3mm") & (df_scalp["kind"] == "tumor") & (df_scalp["depth"] == "mid") & (df_scalp["protocol"] == pn)]["rel_shift_pct"].iloc[0])
        for pn in j_protos
    }

    # Pre-draw random electrode jitter & bad electrode indices for paired comparison
    bad_els_draw = rng_j.integers(0, 16, size=n_rep)
    jit_unit_draw = rng_j.uniform(-1.0, 1.0, size=(n_rep, 16))

    # Precompute z_k-only shifts for each bad electrode 0..15 (fast & exact!)
    zk_only_U = {}
    for e in range(16):
        z_bad = np.full(16, Z0, dtype=np.float64)
        z_bad[e] = Z0 * 5.0
        _, Uz, _ = fwd_tc.solve_basis(s_tc, z_bad)
        zk_only_U[e] = Uz

    joint_rows = []
    for j_deg in [0.0, 0.25, 0.50]:
        # Solve n_rep jittered meshes once (shared across z_k modes & protocols)
        U_jit_only = []
        U_jit_z = []
        for r_i in range(n_rep):
            e_bad = int(bad_els_draw[r_i])
            if j_deg == 0.0:
                U_jit_only.append(U_nom)
                U_jit_z.append(zk_only_U[e_bad])
            else:
                d_ang = np.radians(j_deg * jit_unit_draw[r_i])
                mj = build_jittered_head_mesh(d_ang)
                fwd_j = CEMForward(mj)
                sj = head_conductivity(mj, "4layer")
                _, Uj, _ = fwd_j.solve_basis(sj, Z0)
                z_bad = np.full(16, Z0, dtype=np.float64)
                z_bad[e_bad] = Z0 * 5.0
                _, Ujz, _ = fwd_j.solve_basis(sj, z_bad)
                U_jit_only.append(Uj)
                U_jit_z.append(Ujz)

        for pn in j_protos:
            pairs = protos[pn]
            vn = V_nom[pn]
            vn_norm = float(np.linalg.norm(vn))
            tum_pct = tum_mid_ref[pn]

            for z_mode in ["OFF", "1el_5x_unmasked", "1el_5x_masked"]:
                s_joint = np.zeros(n_rep)
                s_jit = np.zeros(n_rep)
                s_z = np.zeros(n_rep)
                for r_i in range(n_rep):
                    e_bad = int(bad_els_draw[r_i])
                    if z_mode == "1el_5x_masked":
                        mask = touching_electrode_mask(pairs, [e_bad])
                    else:
                        mask = np.ones(len(pairs), dtype=bool)
                    denom = float(np.linalg.norm(vn[mask]))
                    vj = extract_voltages(U_jit_only[r_i], pairs)
                    s_jit[r_i] = 100.0 * float(np.linalg.norm(vj[mask] - vn[mask]) / denom)
                    if z_mode == "OFF":
                        s_z[r_i] = 0.0
                        s_joint[r_i] = s_jit[r_i]
                    else:
                        vz = extract_voltages(zk_only_U[e_bad], pairs)
                        vjz = extract_voltages(U_jit_z[r_i], pairs)
                        s_z[r_i] = 100.0 * float(np.linalg.norm(vz[mask] - vn[mask]) / denom)
                        s_joint[r_i] = 100.0 * float(np.linalg.norm(vjz[mask] - vn[mask]) / denom)

                med_j = float(np.median(s_joint))
                p95_j = float(np.percentile(s_joint, 95))
                if j_deg > 0.0 and z_mode != "OFF":
                    add_ratio = float(np.median(s_joint / np.maximum(s_jit + s_z, 1e-12)))
                    quad_ratio = float(np.median(s_joint / np.maximum(np.sqrt(s_jit ** 2 + s_z ** 2), 1e-12)))
                else:
                    add_ratio = float("nan")
                    quad_ratio = float("nan")

                joint_rows.append({
                    "protocol": pn, "jitter_deg": j_deg, "z_mode": z_mode, "n": n_rep,
                    "jit_only_med_pct": float(np.median(s_jit)),
                    "z_only_med_pct": float(np.median(s_z)),
                    "joint_med_pct": med_j, "joint_p95_pct": p95_j,
                    "ratio_vs_sum": add_ratio, "ratio_vs_quad": quad_ratio,
                    "tumor_mid_pct": tum_pct,
                    "sar_med": float(tum_pct / med_j) if med_j > 1e-12 else float("inf"),
                    "sar_p95": float(tum_pct / p95_j) if p95_j > 1e-12 else float("inf"),
                })

    df_joint = pd.DataFrame(joint_rows)
    df_joint.to_csv(RES_DIR / "exp3c_joint_jitter_contact.csv", index=False)
    log(df_joint[["protocol", "jitter_deg", "z_mode", "jit_only_med_pct", "z_only_med_pct", "joint_med_pct", "joint_p95_pct", "ratio_vs_sum", "ratio_vs_quad", "sar_med", "sar_p95"]].to_string(index=False))
    log(f"Step 3 finished in {time.perf_counter() - t0:.2f} s")
    return df_scalp, df_sloc, df_joint


def main() -> None:
    t_all = time.perf_counter()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log("=== STAGE 3B-EXPLORE-TINYGN RUN ===")
    log("Conductivity label: PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX")
    log("Dual-frequency (10/100 kHz) slots: UNVERIFIED_NEEDS_LITERATURE (untouched)")
    log("2D unit-depth slice (h_z = 1 m) applies to all z_l values.")

    protos = build_cem_protocols(16)
    thick_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False, r_brain=0.72, r_csf=0.76, r_skull=0.85)
    thick_f = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=True, r_brain=0.72, r_csf=0.76, r_skull=0.85)
    fwd_tc = CEMForward(thick_c)
    fwd_tf = CEMForward(thick_f)
    s_tc = head_conductivity(thick_c, "4layer")
    s_tf = head_conductivity(thick_f, "4layer")
    roi_mask_c = thick_c.tri_region == 0
    roi_xy_c = np.stack([thick_c.tri_centroid[roi_mask_c, 0] / thick_c.a, thick_c.tri_centroid[roi_mask_c, 1] / thick_c.b], axis=1)

    # Generate canonical thick 4-layer datasets ONCE (reused across Steps 1, 2, 3)
    t_gen = time.perf_counter()
    rng_tr = np.random.default_rng(SEED)
    rng_va = np.random.default_rng(SEED + 500)
    rng_te = np.random.default_rng(SEED + 1000)

    tr_cx, tr_cy, tr_ri, tr_si = sample_brain_anomalies(rng_tr, thick_c, 400)
    va_cx, va_cy, va_ri, va_si = sample_brain_anomalies(rng_va, thick_c, 200)
    te_cx, te_cy, te_ri, te_si = sample_brain_anomalies(rng_te, thick_f, 300)

    val_xy = np.stack([va_cx / thick_c.a, va_cy / thick_c.b], axis=1)
    te_xy = np.stack([te_cx / thick_f.a, te_cy / thick_f.b], axis=1)

    loc_protos = ["skip5_d6", "hybrid_full"]
    V_ref_c, dV_tr = generate_dataset(thick_c, fwd_tc, s_tc, protos, loc_protos, tr_cx, tr_cy, tr_ri, tr_si)
    _, dV_va = generate_dataset(thick_c, fwd_tc, s_tc, protos, loc_protos, va_cx, va_cy, va_ri, va_si)
    V_ref_f, dV_te = generate_dataset(thick_f, fwd_tf, s_tf, protos, loc_protos, te_cx, te_cy, te_ri, te_si)
    log(f"Generated canonical thick 4-layer data (400 tr + 200 val coarse + 300 te fine) in {time.perf_counter() - t_gen:.2f} s")

    winners_cache, df_lam, df_noser, df_win, df_gcv = run_step1(
        thick_c, fwd_tc, s_tc, roi_mask_c, roi_xy_c, protos,
        V_ref_c, V_ref_f, dV_va, val_xy, dV_te, te_xy, te_si, log,
    )

    df_cnn, df_comp = run_step2(
        thick_c, fwd_tc, s_tc, roi_mask_c, roi_xy_c, protos,
        V_ref_c, V_ref_f, dV_tr,
        {pn: dV_va[pn][:100] for pn in loc_protos},
        {pn: dV_te[pn][:200] for pn in loc_protos},
        te_xy, te_si, winners_cache, log,
    )

    df_scalp, df_sloc, df_joint = run_step3(
        thick_c, thick_f, protos, V_ref_c, V_ref_f, dV_va, val_xy, dV_te, te_xy, te_si, log,
    )

    wall = time.perf_counter() - t_all
    log(f"\nTotal Stage 3B-Explore-TinyGN wall time: {wall:.2f} s")
    (LOG_DIR / "run_experiments.txt").write_text("\n".join(lines) + "\n")

    summary = {
        "wall_time_s": wall,
        "seed": SEED,
        "labels": {
            "conductivities": "PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX",
            "dual_freq_slots": "UNVERIFIED_NEEDS_LITERATURE",
            "bytes_and_quant": "ESTIMATED_INT8_BYTES + SIMULATED_INT8_EVAL",
            "latency": "DESKTOP_CPU_TIMING_ONLY",
            "contact_impedance_2d": "2D unit-depth slice (h_z = 1 m)",
        },
        "counts": {
            "step1_lam_rows": len(df_lam),
            "step1_noser_rows": len(df_noser),
            "step2_cnn_rows": len(df_cnn),
            "step2_pareto_rows": len(df_comp),
            "step3_scalp_atten_rows": len(df_scalp),
            "step3_scalp_loc_rows": len(df_sloc),
            "step3_joint_rows": len(df_joint),
        },
        "gcv_lcurve": df_gcv.to_dict(orient="records"),
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
