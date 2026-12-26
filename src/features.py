"""Deterministic feature extractors for 16-electrode adjacent EIT (`208` channels).

Verified row-major protocol layout from `pyeit 1.2.4`: `(16 excitations, 13 measurements)`.
IMPORTANT: `F2_hankel_svd` is a *discrete Hilbert-Hankel (8x9) + matrix-pencil (r=2) +
16x13 protocol-matrix SVD singularity proxy* — NOT a full 3D D-bar CGO reconstruction.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.signal import hilbert


def _safe_entropy_and_eff_rank(s: np.ndarray) -> tuple[float, float]:
    p = s**2
    tot = float(p.sum())
    if tot <= 1e-30:
        return 0.0, 0.0
    p = p / tot
    p = p[p > 1e-30]
    ent = float(-np.sum(p * np.log(p)))
    return ent, float(np.exp(ent))


def _matrix_pencil_poles(U: np.ndarray, r: int = 2) -> np.ndarray:
    """ESPRIT / matrix-pencil poles from rank-r left singular subspace `U` (L x r)."""
    U1 = U[:-1, :r]
    U2 = U[1:, :r]
    try:
        psi = np.linalg.pinv(U1) @ U2
        z = np.linalg.eigvals(psi)
    except np.linalg.LinAlgError:
        z = np.zeros(r, dtype=np.complex128)
    order = np.argsort(np.abs(1.0 - np.abs(z)))
    return z[order]


def extract_f0_norm(X: np.ndarray) -> np.ndarray:
    """F0_norm (3 dims): [||x||_2, max|x|, std(x)]."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    l2 = np.linalg.norm(X, axis=1, keepdims=True)
    mx = np.max(np.abs(X), axis=1, keepdims=True)
    sd = np.std(X, axis=1, keepdims=True)
    return np.hstack([l2, mx, sd])


def extract_f1_dv_norm(X: np.ndarray) -> np.ndarray:
    """F1_dv_norm (208 dims): dimensionless normalized boundary difference dV / ||v_ref||_2."""
    return np.atleast_2d(np.asarray(X, dtype=np.float64)).copy()


def extract_f2_single(x: np.ndarray) -> np.ndarray:
    """Extract 32-dim discrete Hilbert-Hankel + matrix-pencil + 16x13 SVD proxy for one frame."""
    out = np.zeros(32, dtype=np.float64)
    norm_x = float(np.linalg.norm(x))
    if norm_x <= 1e-15 or not np.isfinite(norm_x):
        return out

    M = x.reshape(16, 13)
    p = M.mean(axis=1)
    if float(np.linalg.norm(p)) > 1e-15:
        z_sig = hilbert(p)
        L = 8
        K = 16 - L + 1  # 9 -> 8x9 complex Hankel matrix
        H = np.empty((L, K), dtype=np.complex128)
        for i in range(L):
            H[i] = z_sig[i : i + K]
        U, sH, _ = np.linalg.svd(H, full_matrices=False)
        s0 = float(sH[0]) if sH[0] > 1e-15 else 1.0
        out[0:6] = sH[:6]
        out[6:12] = sH[:6] / s0
        _, eff_h = _safe_entropy_and_eff_rank(sH)
        out[12] = float(sH[1] / s0) if len(sH) > 1 else 0.0
        out[13] = float(sH[2] / s0) if len(sH) > 2 else 0.0
        out[14] = eff_h

        z_poles = _matrix_pencil_poles(U, r=2)
        out[15] = min(abs(1.0 - abs(z_poles[0])), 10.0)
        out[16] = min(abs(1.0 - abs(z_poles[1])), 10.0)
        ang0 = float(np.angle(z_poles[0]))
        out[17] = np.cos(ang0)
        out[18] = np.sin(ang0)
        for k in range(2):
            denom = 1.0 - z_poles[k]
            if abs(denom) > 1e-6:
                wk = 1j * (1.0 + z_poles[k]) / denom
                out[19 + k] = min(float(np.log1p(abs(wk.imag))), 15.0)
            else:
                out[19 + k] = 15.0

    Um, sM, _ = np.linalg.svd(M, full_matrices=False)
    sm0 = float(sM[0]) if sM[0] > 1e-15 else 1.0
    out[21:27] = sM[:6]
    _, eff_m = _safe_entropy_and_eff_rank(sM)
    out[27] = float(sM[1] / sm0) if len(sM) > 1 else 0.0
    out[28] = float(sM[2] / sm0) if len(sM) > 2 else 0.0
    out[29] = eff_m
    el_angles = -np.arange(16) * (2.0 * np.pi / 16.0)
    w = Um[:, 0] ** 2
    out[30] = float(np.sum(w * np.cos(el_angles)))
    out[31] = float(np.sum(w * np.sin(el_angles)))
    return np.nan_to_num(out, nan=0.0, posinf=15.0, neginf=-15.0)


def extract_f2_hankel_svd(X: np.ndarray) -> np.ndarray:
    """F2_hankel_svd (32 dims): Hilbert-Hankel + matrix-pencil + 16x13 protocol-SVD proxy."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    out = np.empty((X.shape[0], 32), dtype=np.float64)
    for i in range(X.shape[0]):
        out[i] = extract_f2_single(X[i])
    return out


def extract_f3_hybrid(X: np.ndarray) -> np.ndarray:
    """F3_hybrid (240 dims): [F1_dv_norm (208), F2_hankel_svd (32)]."""
    return np.hstack([extract_f1_dv_norm(X), extract_f2_hankel_svd(X)])


def build_fd_complex_features(v_f1: np.ndarray, v_f2: np.ndarray) -> np.ndarray:
    """Build 416-dim real feature vector `[Re(dV_fd), Im(dV_fd)]` for 2-freq complex fdEIT.

    Computes `dV_fd = (V_f2 - V_f1) / ||V_f1||_2` per frame, preserving imaginary components.
    """
    v1 = np.atleast_2d(np.asarray(v_f1, dtype=np.complex128))
    v2 = np.atleast_2d(np.asarray(v_f2, dtype=np.complex128))
    norms = np.linalg.norm(v1, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-15, norms, 1.0)
    dv_fd = np.where(norms > 1e-15, (v2 - v1) / safe_norms, 0.0)
    return np.hstack([np.real(dv_fd), np.imag(dv_fd)])


EXTRACTORS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "F0_norm": extract_f0_norm,
    "F1_dv_norm": extract_f1_dv_norm,
    "F2_hankel_svd": extract_f2_hankel_svd,
    "F3_hybrid": extract_f3_hybrid,
}


def extract_batch(X: np.ndarray, feature_name: str = "F1_dv_norm") -> np.ndarray:
    """Extract named feature family (`F0_norm`, `F1_dv_norm`, `F2_hankel_svd`, `F3_hybrid`)."""
    if feature_name not in EXTRACTORS:
        raise KeyError(f"Unknown feature family {feature_name!r}; expected one of {list(EXTRACTORS)}")
    return EXTRACTORS[feature_name](X)
