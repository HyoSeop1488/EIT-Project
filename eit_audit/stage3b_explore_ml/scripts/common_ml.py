"""Shared read-only helpers for Stage 3B-Explore-ML.

Reuses src/sim_pyeit.py and src/features.py without mutating repo core.
Supports:
- Fast exact single-LU multi-protocol solver (adj_d1, skip3_d4, hybrid_full)
- Verified exact 32x symmetry permutations (16 cyclic shifts x 2 mirror flips)
- Balanced dataset generation matching Stage 2A/2B conductivities & independent meshes
- Adapted F2_hankel_svd & sub-blocks for arbitrary (16, C) protocols
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pyeit.eit.protocol as protocol_mod
from pyeit.eit.fem import EITForward
from pyeit.eit.protocol import PyEITProtocol
from scipy.signal import hilbert
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.features import _matrix_pencil_poles, _safe_entropy_and_eff_rank
from src.sim_pyeit import angle_to_sector8, build_mesh, solve_frame

EXP_DIR = ROOT / "eit_audit" / "stage3b_explore_ml"
RES_DIR = EXP_DIR / "results"
LOG_DIR = EXP_DIR / "logs"
PLOT_DIR = EXP_DIR / "plots"

SEED = 42
N_EL = 16

# Exact Stage 2A/2B baseline conductivities (PEM 2-layer cranial: NO_SCALP, NO_CSF)
SIGMA_EXT = 0.25
SIGMA_BRAIN_NOM = 0.107
SIGMA_BRAIN_RNG = (0.090, 0.120)
SIGMA_SKULL_NOM = 0.010
SIGMA_SKULL_RNG = (0.0043, 0.018)
SIGMA_EDEMA_RNG = (0.118, 0.160)
SIGMA_TUMOR_RNG = (0.250, 0.500)
R_BRAIN = 0.75
R_MIN_CENTER = 0.12
R_INC_RNG = (0.04, 0.15)
R_BOUND_MARGIN_EXT = 0.05
R_BOUND_MARGIN_CRAN = 0.04


def build_protocols(n_el: int = N_EL) -> Dict[str, Tuple[PyEITProtocol, ...]]:
    p_adj = protocol_mod.create(n_el=n_el, dist_exc=1, step_meas=1, parser_meas="std")
    p_s3 = protocol_mod.create(n_el=n_el, dist_exc=4, step_meas=1, parser_meas="std")
    return {
        "adj_d1": (p_adj,),
        "skip3_d4": (p_s3,),
        "hybrid_full": (p_adj, p_s3),
    }


def extract_protocol_matrix(E: np.ndarray, proto: PyEITProtocol) -> np.ndarray:
    """Compute voltage vector from grounded-basis electrode potential matrix E[src, meas]."""
    ex = proto.ex_mat
    meas = proto.meas_mat
    if meas.ndim == 3:
        # shape (n_exc, n_meas, 2)
        n_exc, n_meas, _ = meas.shape
        out = np.empty((n_exc, n_meas), dtype=E.dtype)
        for i in range(n_exc):
            a, b = int(ex[i, 0]), int(ex[i, 1])
            n = meas[i, :, 0]
            m = meas[i, :, 1]
            out[i] = (E[a, n] - E[b, n]) - (E[a, m] - E[b, m])
        return out.reshape(-1)
    # 2D fallback (k, 2)
    ex_rep = np.repeat(ex, proto.n_meas, axis=0)
    a, b = ex_rep[:, 0], ex_rep[:, 1]
    n, m = meas[:, 0], meas[:, 1]
    return (E[a, n] - E[b, n]) - (E[a, m] - E[b, m])


def solve_multi_protocol(
    fwd_adj: EITForward,
    perm: np.ndarray,
    protocols: Dict[str, Tuple[PyEITProtocol, ...]],
) -> Dict[str, np.ndarray]:
    """Factorize K once and solve all protocols exactly (parity < 1e-13 vs EITForward)."""
    mesh = fwd_adj.mesh
    el = mesh.el_pos
    fwd_adj.assemble_pde(perm=perm)
    lu = splu(fwd_adj.kg.tocsc())
    n_el = len(el)
    rhs = np.zeros((mesh.n_nodes, n_el), dtype=np.float64)
    for i in range(n_el):
        if el[i] != mesh.ref_node:
            rhs[el[i], i] = 1.0
    phi_basis = lu.solve(rhs)
    E = phi_basis[el, :].T  # E[src, meas_el]
    out: Dict[str, np.ndarray] = {}
    for name, plist in protocols.items():
        if len(plist) == 1:
            out[name] = extract_protocol_matrix(E, plist[0])
        else:
            out[name] = np.concatenate([extract_protocol_matrix(E, p) for p in plist])
    return out


def build_channel_perm_single(proto: PyEITProtocol, map_el: Callable[[int], int]) -> Tuple[np.ndarray, np.ndarray]:
    """Build exact (perm_idx, sign_vec) such that v_new[k] = sign_vec[k] * v_old[perm_idx[k]].

    Specifically, if the physical conductivity is transformed by T and electrode `e` moves to
    angle of `map_el(e)` (so old electrode index `map_el(e)` now sits where `e` was), then
    v_transformed[k] = sign_vec[k] * v_orig[perm_idx[k]].
    """
    meas = proto.meas_mat
    ex = proto.ex_mat
    n_exc = ex.shape[0]
    n_meas = meas.shape[1] if meas.ndim == 3 else proto.n_meas

    lookup: Dict[Tuple[int, int, int, int], Tuple[int, float]] = {}
    idx = 0
    for i in range(n_exc):
        a, b = int(ex[i, 0]), int(ex[i, 1])
        for j in range(n_meas):
            if meas.ndim == 3:
                n, m = int(meas[i, j, 0]), int(meas[i, j, 1])
            else:
                n, m = int(meas[idx, 0]), int(meas[idx, 1])
            lookup[(a, b, n, m)] = (idx, +1.0)
            lookup[(b, a, n, m)] = (idx, -1.0)
            lookup[(a, b, m, n)] = (idx, -1.0)
            lookup[(b, a, m, n)] = (idx, +1.0)
            idx += 1

    perm_idx = np.empty(idx, dtype=np.int32)
    sign_vec = np.empty(idx, dtype=np.float64)
    k = 0
    for i in range(n_exc):
        a, b = map_el(int(ex[i, 0])), map_el(int(ex[i, 1]))
        for j in range(n_meas):
            if meas.ndim == 3:
                n, m = map_el(int(meas[i, j, 0])), map_el(int(meas[i, j, 1]))
            else:
                n, m = map_el(int(meas[k, 0])), map_el(int(meas[k, 1]))
            if (a, b, n, m) not in lookup:
                raise KeyError(f"Mapped tuple {(a, b, n, m)} missing in protocol lookup!")
            perm_idx[k], sign_vec[k] = lookup[(a, b, n, m)]
            k += 1
    return perm_idx, sign_vec


def build_channel_perm(plist: Tuple[PyEITProtocol, ...], map_el: Callable[[int], int]) -> Tuple[np.ndarray, np.ndarray]:
    idxs, signs = [], []
    offset = 0
    for p in plist:
        pi, sv = build_channel_perm_single(p, map_el)
        idxs.append(pi + offset)
        signs.append(sv)
        offset += pi.shape[0]
    return np.concatenate(idxs), np.concatenate(signs)


def build_symmetry_group(mesh, plist: Tuple[PyEITProtocol, ...]) -> Dict[str, object]:
    """Compute exact angular positions of electrodes and 32 symmetry ops (16 shifts x 2 flips).

    Determines electrode orientation directly from `mesh.node[mesh.el_pos]` (never guessed).
    Returns mapping arrays so transformed vector is `v_orig[perm_idx] * sign_vec` and
    corresponding transformed geometry `(x, y)` and `sector8` are exact.
    """
    el_xy = mesh.node[mesh.el_pos]
    el_ang = np.mod(np.degrees(np.arctan2(el_xy[:, 1], el_xy[:, 0])), 360.0)
    # Determine signed step between e0 and e1
    step_raw = (el_ang[1] - el_ang[0] + 540.0) % 360.0 - 180.0
    step_sign = 1.0 if step_raw > 0 else -1.0  # +1 if CCW, -1 if CW
    step_deg = float(np.round(step_raw))  # +22.5 or -22.5

    # Helper: nearest electrode index for target angle (in deg)
    def nearest_el(ang_deg: float) -> int:
        d = np.abs((el_ang - ang_deg + 540.0) % 360.0 - 180.0)
        return int(np.argmin(d))

    # Build lookup for each op: physical transform T on (x, y)
    # If we transform the inclusion by T:
    #   new potential at electrode e == old potential at electrode T^{-1}(e).
    ops = []
    for flip in (0, 1):
        # flip=0: identity; flip=1: reflect across x-axis (x, y) -> (x, -y) (i.e. theta -> -theta)
        # Note: T^{-1} for reflection across x-axis is itself!
        for k in range(N_EL):
            # Rotate by +k * 22.5 deg (CCW) after optional x-axis reflection:
            # T(theta) = (-theta if flip else theta) + k*22.5
            # T^{-1}(theta_e) = -(theta_e - k*22.5) if flip else (theta_e - k*22.5)
            rot_ccw = k * 22.5
            def _make_map(rot_val: float, do_flip: int):
                def _m(e: int) -> int:
                    th = el_ang[e] - rot_val
                    if do_flip:
                        th = -th
                    return nearest_el(th)
                return _m
            m_fn = _make_map(rot_ccw, flip)
            # Verify bijection
            mapped = [m_fn(e) for e in range(N_EL)]
            assert len(set(mapped)) == N_EL, f"Non-bijective symmetry map flip={flip}, k={k}"
            perm_idx, sign_vec = build_channel_perm(plist, m_fn)
            ops.append({
                "flip": flip,
                "k_ccw": k,
                "rot_deg_ccw": rot_ccw,
                "map_el": m_fn,
                "perm_idx": perm_idx,
                "sign_vec": sign_vec,
            })

    # Also build exact "flip+180" (theta -> 180 - theta, i.e., flip across y-axis)
    # Notice flip=1, k_ccw=8 gives T(theta) = -theta + 180 = 180 - theta!
    return {
        "el_ang_deg": el_ang,
        "step_deg": step_deg,
        "step_sign": step_sign,
        "ops": ops,
    }


def transform_xy_by_op(x: np.ndarray, y: np.ndarray, op: dict) -> Tuple[np.ndarray, np.ndarray]:
    yy = -y if op["flip"] else y
    th = np.deg2rad(op["rot_deg_ccw"])
    c, s = np.cos(th), np.sin(th)
    return c * x - s * yy, s * x + c * yy


def add_awgn(V: np.ndarray, V_ref: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Stage 2A/2B AWGN convention: sigma_ch = ||V_ref||_2 * 10^(-SNR/20) / sqrt(M)."""
    norms = np.linalg.norm(V_ref, axis=1, keepdims=True)
    M = V.shape[1]
    sigma = (norms * (10.0 ** (-snr_db / 20.0))) / np.sqrt(M)
    return V + rng.normal(0.0, 1.0, size=V.shape) * sigma


def add_regime_b_noise(V: np.ndarray, V_ref: np.ndarray, rng: np.random.Generator, clean_frac: float = 0.20) -> np.ndarray:
    """Regime B noise augmentation: 20% clean + 80% U[20, 60] dB AWGN."""
    N, M = V.shape
    norms = np.linalg.norm(V_ref, axis=1)
    is_clean = rng.random(N) < clean_frac
    snrs = rng.uniform(20.0, 60.0, size=N)
    sigma = np.where(is_clean, 0.0, (norms * (10.0 ** (-snrs / 20.0))) / np.sqrt(M))
    return V + rng.normal(0.0, 1.0, size=V.shape) * sigma[:, None]


def generate_multi_proto_split(
    mode: str,
    n_layer: int,
    n_normal: int,
    n_single: int,
    n_multi2: int,
    seed: int,
    protocols: Dict[str, Tuple[PyEITProtocol, ...]],
) -> Dict[str, object]:
    """Generate identical lesion geometry across all protocols in `protocols` using 1 LU/sample."""
    rng = np.random.default_rng(seed)
    mesh = build_mesh(n_el=N_EL, n_layer=n_layer, perm_init=1.0, n_fan=8)
    fwd_adj = EITForward(mesh, protocols["adj_d1"][0])

    centroids = mesh.node[mesh.element].mean(axis=1)
    rc = np.hypot(centroids[:, 0], centroids[:, 1])

    if mode == "extremity":
        skull_mask = np.zeros(mesh.n_elems, dtype=bool)
        elig = np.ones(mesh.n_elems, dtype=bool)
        r_max_outer = 1.0 - R_BOUND_MARGIN_EXT
        perm_nom = np.full(mesh.n_elems, SIGMA_EXT, dtype=np.float64)
        sub_choices = ["low_pos_edema", "high_pos_tumor", "neg_contrast"]
    elif mode == "cranial":
        skull_mask = rc >= R_BRAIN
        elig = ~skull_mask
        r_max_outer = R_BRAIN - R_BOUND_MARGIN_CRAN
        perm_nom = np.where(skull_mask, SIGMA_SKULL_NOM, SIGMA_BRAIN_NOM).astype(np.float64)
        sub_choices = ["low_pos_edema", "high_pos_tumor"]
    else:
        raise ValueError(mode)

    v_nom = solve_multi_protocol(fwd_adj, perm_nom, protocols)
    total = n_normal + n_single + n_multi2

    V = {k: np.empty((total, v_nom[k].shape[0]), dtype=np.float32) for k in protocols}
    V_ref = {k: np.empty((total, v_nom[k].shape[0]), dtype=np.float32) for k in protocols}
    y = np.zeros(total, dtype=np.int8)
    sec8 = np.full(total, -1, dtype=np.int8)
    cx_arr = np.full(total, np.nan, dtype=np.float32)
    cy_arr = np.full(total, np.nan, dtype=np.float32)
    r_inc_arr = np.full(total, np.nan, dtype=np.float32)
    contrast_arr = np.ones(total, dtype=np.float32)
    subtype_arr: List[str] = []

    def draw_bg():
        if mode == "extremity":
            return SIGMA_EXT, perm_nom, v_nom
        s_bg = float(rng.uniform(*SIGMA_BRAIN_RNG))
        s_sk = float(rng.uniform(*SIGMA_SKULL_RNG))
        p_bg = np.where(skull_mask, s_sk, s_bg).astype(np.float64)
        v_rs = solve_multi_protocol(fwd_adj, p_bg, protocols)
        return s_bg, p_bg, v_rs

    def sample_inc(subtype: str, s_bg: float) -> float:
        if mode == "extremity":
            if subtype == "low_pos_edema":
                return float(s_bg * rng.uniform(1.10, 1.50))
            if subtype == "high_pos_tumor":
                return float(s_bg * rng.uniform(2.30, 4.70))
            return float(s_bg * rng.uniform(0.50, 0.80))
        if subtype == "low_pos_edema":
            return float(rng.uniform(max(SIGMA_EDEMA_RNG[0], s_bg * 1.05), SIGMA_EDEMA_RNG[1]))
        return float(rng.uniform(*SIGMA_TUMOR_RNG))

    def sample_circle(sector: int):
        for _ in range(500):
            rad = float(rng.uniform(*R_INC_RNG))
            r_hi = r_max_outer - rad
            u = float(rng.random())
            r_c = float(np.sqrt(R_MIN_CENTER**2 + u * (r_hi**2 - R_MIN_CENTER**2)))
            th = float(np.radians(rng.uniform(sector * 45.0, (sector + 1) * 45.0)))
            cx, cy = r_c * np.cos(th), r_c * np.sin(th)
            hit = elig & (np.hypot(centroids[:, 0] - cx, centroids[:, 1] - cy) <= rad)
            if int(np.sum(hit)) >= 1:
                return cx, cy, rad, hit
        raise RuntimeError(f"Failed to sample circle in sector {sector}")

    idx = 0
    for _ in range(n_normal):
        _, _, v_rs = draw_bg()
        for k in protocols:
            V[k][idx] = v_rs[k].astype(np.float32)
            V_ref[k][idx] = v_rs[k].astype(np.float32)
        subtype_arr.append("normal")
        idx += 1

    # Balanced sectors & subtypes for single-inclusion
    secs = np.tile(np.arange(8, dtype=int), n_single // 8)
    rem = n_single % 8
    if rem:
        secs = np.concatenate([secs, rng.choice(8, size=rem, replace=False)])
    rng.shuffle(secs)

    subs = (sub_choices * (n_single // len(sub_choices)))
    rem_s = n_single % len(sub_choices)
    if rem_s:
        subs.extend(rng.choice(sub_choices, size=rem_s, replace=False).tolist())
    rng.shuffle(subs)

    for j in range(n_single):
        s_bg, p_bg, v_rs = draw_bg()
        cx, cy, rad, hit = sample_circle(int(secs[j]))
        s_inc = sample_inc(subs[j], s_bg)
        perm = p_bg.copy()
        perm[hit] = s_inc
        v_a = solve_multi_protocol(fwd_adj, perm, protocols)
        for k in protocols:
            V[k][idx] = v_a[k].astype(np.float32)
            V_ref[k][idx] = v_rs[k].astype(np.float32)
        y[idx] = 1
        sec8[idx] = angle_to_sector8(cx, cy)
        cx_arr[idx] = cx
        cy_arr[idx] = cy
        r_inc_arr[idx] = rad
        contrast_arr[idx] = s_inc / s_bg
        subtype_arr.append(subs[j])
        idx += 1

    for _ in range(n_multi2):
        s_bg, p_bg, v_rs = draw_bg()
        cx1, cy1, rad1, hit1 = sample_circle(int(rng.integers(0, 8)))
        for _t in range(500):
            cx2, cy2, rad2, hit2 = sample_circle(int(rng.integers(0, 8)))
            if np.hypot(cx2 - cx1, cy2 - cy1) >= rad1 + rad2 + 0.05 and not np.any(hit1 & hit2):
                break
        else:
            raise RuntimeError("Failed to place 2nd inclusion")
        s1 = sample_inc(str(rng.choice(sub_choices)), s_bg)
        s2 = sample_inc(str(rng.choice(sub_choices)), s_bg)
        perm = p_bg.copy()
        perm[hit1] = s1
        perm[hit2] = s2
        v_a = solve_multi_protocol(fwd_adj, perm, protocols)
        for k in protocols:
            V[k][idx] = v_a[k].astype(np.float32)
            V_ref[k][idx] = v_rs[k].astype(np.float32)
        y[idx] = 1
        sec8[idx] = angle_to_sector8(cx1, cy1)
        cx_arr[idx] = cx1
        cy_arr[idx] = cy1
        r_inc_arr[idx] = rad1
        contrast_arr[idx] = max(s1 / s_bg, s2 / s_bg)
        subtype_arr.append("multi2")
        idx += 1

    order = rng.permutation(total)
    for k in protocols:
        V[k] = V[k][order]
        V_ref[k] = V_ref[k][order]
    return {
        "V": V,
        "V_ref": V_ref,
        "y": y[order],
        "sector8": sec8[order],
        "cx": cx_arr[order],
        "cy": cy_arr[order],
        "r_true": np.hypot(cx_arr[order], cy_arr[order]),
        "theta_true": np.mod(np.degrees(np.arctan2(cy_arr[order], cx_arr[order])), 360.0),
        "r_inc": r_inc_arr[order],
        "contrast": contrast_arr[order],
        "subtype": np.array(subtype_arr)[order],
        "mesh": mesh,
        "skull_mask": skull_mask,
        "centroids": centroids,
        "r_max_brain": R_BRAIN if mode == "cranial" else 1.0,
    }


def reshape_protocol_blocks(X: np.ndarray, proto_name: str) -> np.ndarray:
    """Reshape (N, M) flat vector into (N, 16, C) ring tensor preserving excitation order."""
    N, M = X.shape
    if proto_name == "adj_d1":
        assert M == 208
        return X.reshape(N, 16, 13)
    if proto_name == "skip3_d4":
        assert M == 192
        return X.reshape(N, 16, 12)
    if proto_name == "hybrid_full":
        assert M == 400
        a = X[:, :208].reshape(N, 16, 13)
        s = X[:, 208:].reshape(N, 16, 12)
        return np.concatenate([a, s], axis=2)
    raise ValueError(proto_name)


def extract_f2_adapted(X: np.ndarray, proto_name: str) -> np.ndarray:
    """Exact src/features.py F2_hankel_svd logic generalized cleanly to (16, C) protocols.

    Returns 32 dims:
      [0:6]   sH[:6]              (Hankel 8x9 singular values)
      [6:12]  sH[:6] / sH[0]      (Normalized Hankel singular values)
      [12:15] sH[1]/s0, sH[2]/s0, eff_rank(sH)
      [15:17] |1 - |z_0||, |1 - |z_1||   (matrix-pencil pole proximity)
      [17:19] cos(arg(z_0)), sin(arg(z_0))
      [19:21] log1p(|Im(w_0)|), log1p(|Im(w_1)|)  (upper-half-plane Cauchy proxy)
      [21:27] sM[:6]              (16xC protocol-matrix singular values)
      [27:30] sM[1]/sm0, sM[2]/sm0, eff_rank(sM)
      [30:32] weighted u0 cos/sin (dominant excitation angle)
    """
    X3 = reshape_protocol_blocks(np.atleast_2d(np.asarray(X, dtype=np.float64)), proto_name)
    N = X3.shape[0]
    out = np.zeros((N, 32), dtype=np.float64)
    el_angles = -np.arange(16) * (2.0 * np.pi / 16.0)
    cos_a = np.cos(el_angles)
    sin_a = np.sin(el_angles)

    for i in range(N):
        M = X3[i]
        norm_x = float(np.linalg.norm(M))
        if norm_x <= 1e-15 or not np.isfinite(norm_x):
            continue
        p = M.mean(axis=1)
        if float(np.linalg.norm(p)) > 1e-15:
            z_sig = hilbert(p)
            L = 8
            K = 9  # 8x9 complex Hankel matrix
            H = np.empty((L, K), dtype=np.complex128)
            for r in range(L):
                H[r] = z_sig[r : r + K]
            U, sH, _ = np.linalg.svd(H, full_matrices=False)
            s0 = float(sH[0]) if sH[0] > 1e-15 else 1.0
            out[i, 0:6] = sH[:6]
            out[i, 6:12] = sH[:6] / s0
            _, eff_h = _safe_entropy_and_eff_rank(sH)
            out[i, 12] = float(sH[1] / s0) if len(sH) > 1 else 0.0
            out[i, 13] = float(sH[2] / s0) if len(sH) > 2 else 0.0
            out[i, 14] = eff_h
            z_poles = _matrix_pencil_poles(U, r=2)
            out[i, 15] = min(abs(1.0 - abs(z_poles[0])), 10.0)
            out[i, 16] = min(abs(1.0 - abs(z_poles[1])), 10.0)
            ang0 = float(np.angle(z_poles[0]))
            out[i, 17] = np.cos(ang0)
            out[i, 18] = np.sin(ang0)
            for k in range(2):
                denom = 1.0 - z_poles[k]
                if abs(denom) > 1e-6:
                    wk = 1j * (1.0 + z_poles[k]) / denom
                    out[i, 19 + k] = min(float(np.log1p(abs(wk.imag))), 15.0)
                else:
                    out[i, 19 + k] = 15.0
        Um, sM, _ = np.linalg.svd(M, full_matrices=False)
        sm0 = float(sM[0]) if sM[0] > 1e-15 else 1.0
        out[i, 21:27] = sM[:6]
        _, eff_m = _safe_entropy_and_eff_rank(sM)
        out[i, 27] = float(sM[1] / sm0) if len(sM) > 1 else 0.0
        out[i, 28] = float(sM[2] / sm0) if len(sM) > 2 else 0.0
        out[i, 29] = eff_m
        w = Um[:, 0] ** 2
        out[i, 30] = float(np.sum(w * cos_a))
        out[i, 31] = float(np.sum(w * sin_a))
    return np.nan_to_num(out, nan=0.0, posinf=15.0, neginf=-15.0)


def extract_proto_svd_cheap(X: np.ndarray, proto_name: str) -> np.ndarray:
    """Cheap sign-invariant protocol-matrix SVD + per-block L2 energies (6 + 3 + 16 = 25 dims)."""
    X3 = reshape_protocol_blocks(np.atleast_2d(np.asarray(X, dtype=np.float64)), proto_name)
    N = X3.shape[0]
    out = np.zeros((N, 25), dtype=np.float64)
    for i in range(N):
        M = X3[i]
        sM = np.linalg.svd(M, compute_uv=False)
        sm0 = float(sM[0]) if sM[0] > 1e-15 else 1.0
        out[i, 0:6] = sM[:6]
        _, eff_m = _safe_entropy_and_eff_rank(sM)
        out[i, 6] = float(sM[1] / sm0) if len(sM) > 1 else 0.0
        out[i, 7] = float(sM[2] / sm0) if len(sM) > 2 else 0.0
        out[i, 8] = eff_m
        out[i, 9:25] = np.linalg.norm(M, axis=1)
    return out


def compute_loc_metrics(
    x_pred: np.ndarray,
    y_pred: np.ndarray,
    x_true: np.ndarray,
    y_true: np.ndarray,
    R_norm: float,
) -> Dict[str, float]:
    pe = np.hypot(x_pred - x_true, y_pred - y_true)
    pe_r = pe / R_norm
    th_p = np.degrees(np.arctan2(y_pred, x_pred))
    th_t = np.degrees(np.arctan2(y_true, x_true))
    ang_err = np.abs((th_p - th_t + 180.0) % 360.0 - 180.0)
    r_p = np.hypot(x_pred, y_pred)
    r_t = np.hypot(x_true, y_true)
    rad_err = np.abs(r_p - r_t)
    # Bias slope through origin: sum(r_p*r_t)/sum(r_t^2)
    slope = float(np.sum(r_p * r_t) / np.sum(r_t**2))
    # Sector-8 accuracy
    s_p = (np.floor(np.mod(th_p, 360.0) / 45.0).astype(int)) % 8
    s_t = (np.floor(np.mod(th_t, 360.0) / 45.0).astype(int)) % 8
    s8_acc = float(np.mean(s_p == s_t))

    out = {
        "pe_r_med": float(np.median(pe_r)),
        "pe_r_p90": float(np.quantile(pe_r, 0.90)),
        "ang_med": float(np.median(ang_err)),
        "ang_p90": float(np.quantile(ang_err, 0.90)),
        "rad_med": float(np.median(rad_err)),
        "rad_p90": float(np.quantile(rad_err, 0.90)),
        "r_bias_slope": slope,
        "s8_acc": s8_acc,
    }
    for name, mask in [
        ("deep", r_t < 0.30),
        ("mid", (r_t >= 0.30) & (r_t < 0.55)),
        ("shallow", r_t >= 0.55),
    ]:
        if np.any(mask):
            out[f"pe_r_{name}_med"] = float(np.median(pe_r[mask]))
            out[f"ang_{name}_med"] = float(np.median(ang_err[mask]))
            out[f"rad_{name}_med"] = float(np.median(rad_err[mask]))
            out[f"n_{name}"] = int(np.sum(mask))
        else:
            out[f"pe_r_{name}_med"] = float("nan")
            out[f"ang_{name}_med"] = float("nan")
            out[f"rad_{name}_med"] = float("nan")
            out[f"n_{name}"] = 0
    return out
