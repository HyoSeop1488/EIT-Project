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


def extract_f_abs(X: np.ndarray) -> np.ndarray:
    """Cheap sign-invariant magnitude feature `|X|` (ported from Stage 3B-Explore-ML)."""
    return np.abs(np.atleast_2d(np.asarray(X, dtype=np.float64)))


def normalize_global_l2(
    V: np.ndarray,
    V_ref: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Compute dimensionless `(V - V_ref) / ||V_ref||_2` per frame (real or complex).

    Preferred over `channelwise_abs`, which amplifies white noise on small opposite-side channels.
    """
    v_arr = np.asarray(V)
    r_arr = np.asarray(V_ref)
    if v_arr.ndim == 1:
        denom = float(np.linalg.norm(r_arr))
        return (v_arr - r_arr) / denom if denom > eps else np.zeros_like(v_arr)
    norms = np.linalg.norm(r_arr, axis=-1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    return np.where(norms > eps, (v_arr - r_arr) / safe, 0.0)


def rescale_alpha_real(
    v: np.ndarray,
    v_ref: np.ndarray,
    normalize: bool = False,
    eps: float = 1e-30,
) -> tuple[np.ndarray, np.ndarray | float]:
    """Remove global scalar gain jump via `alpha = <v, v_ref> / <v_ref, v_ref>`.

    Returns `(residual, alpha)` where `residual = v - alpha * v_ref` (optionally divided by `||v_ref||_2`).
    Supports 1D `(M,)` frames or 2D `(N, M)` batches against 1D or 2D `v_ref`.
    """
    v_arr = np.asarray(v, dtype=np.float64)
    r_arr = np.asarray(v_ref, dtype=np.float64)
    is_1d = v_arr.ndim == 1
    if is_1d:
        denom = float(np.dot(r_arr, r_arr))
        alpha = float(np.dot(v_arr, r_arr) / denom) if denom > eps else 1.0
        res = v_arr - alpha * r_arr
        if normalize:
            nr = float(np.linalg.norm(r_arr))
            res = res / nr if nr > eps else np.zeros_like(res)
        return res, alpha

    r2 = r_arr[None, :] if r_arr.ndim == 1 else r_arr
    denom = np.sum(r2 * r2, axis=1, keepdims=True)
    num = np.sum(v_arr * r2, axis=1, keepdims=True)
    alpha_vec = np.where(denom > eps, num / np.where(denom > eps, denom, 1.0), 1.0)
    res = v_arr - alpha_vec * r2
    if normalize:
        nr = np.linalg.norm(r2, axis=1, keepdims=True)
        res = np.where(nr > eps, res / np.where(nr > eps, nr, 1.0), 0.0)
    return res, alpha_vec[:, 0]


def align_alpha_complex(
    v: np.ndarray,
    v_ref: np.ndarray,
    normalize: bool = False,
    eps: float = 1e-30,
) -> tuple[np.ndarray, np.ndarray | complex]:
    """Remove global complex gain and phase offset via `alpha_c = <v_ref, v> / <v_ref, v_ref>`.

    Minimizes `||v - alpha_c * v_ref||_2` (conjugate-linear in `v_ref`, matching `np.vdot(v_ref, v)`).
    Returns `(residual, alpha_c)` where `residual = v - alpha_c * v_ref` (optionally `/ ||v_ref||_2`).
    """
    v_arr = np.asarray(v, dtype=np.complex128)
    r_arr = np.asarray(v_ref, dtype=np.complex128)
    if v_arr.ndim == 1:
        denom = complex(np.vdot(r_arr, r_arr))
        alpha_c = complex(np.vdot(r_arr, v_arr) / denom) if abs(denom) > eps else 1.0 + 0.0j
        res = v_arr - alpha_c * r_arr
        if normalize:
            nr = float(np.linalg.norm(r_arr))
            res = res / nr if nr > eps else np.zeros_like(res)
        return res, alpha_c

    r2 = r_arr[None, :] if r_arr.ndim == 1 else r_arr
    denom = np.sum(np.conj(r2) * r2, axis=1, keepdims=True)
    num = np.sum(np.conj(r2) * v_arr, axis=1, keepdims=True)
    alpha_vec = np.where(np.abs(denom) > eps, num / np.where(np.abs(denom) > eps, denom, 1.0), 1.0 + 0.0j)
    res = v_arr - alpha_vec * r2
    if normalize:
        nr = np.linalg.norm(r2, axis=1, keepdims=True)
        res = np.where(nr > eps, res / np.where(nr > eps, nr, 1.0), 0.0)
    return res, alpha_vec[:, 0]


def calibrate_ci_complex(
    v_f1: np.ndarray,
    v_f2: np.ndarray,
    v_ref_f1: np.ndarray,
    v_ref_f2: np.ndarray,
    eps: float = 1e-30,
) -> Dict[str, np.ndarray]:
    """Per-channel complex ratio calibration `c_i = v_ref_f2 / v_ref_f1` for dual-frequency fdEIT.

    Suppresses static inter-frequency gain/phase mismatch (e.g., Nolte `14833292` profile) to
    machine precision on clean reference frames:
        ddv_fd_c      = v_f2 - c_i * v_f1
        ddv_fd_c_norm = ddv_fd_c / ||v_ref_f2||_2
    """
    v1 = np.asarray(v_f1, dtype=np.complex128)
    v2 = np.asarray(v_f2, dtype=np.complex128)
    r1 = np.asarray(v_ref_f1, dtype=np.complex128)
    r2 = np.asarray(v_ref_f2, dtype=np.complex128)

    safe_r1 = np.where(np.abs(r1) > eps, r1, 1.0 + 0.0j)
    c_i = np.where(np.abs(r1) > eps, r2 / safe_r1, 0.0 + 0.0j)
    ddv_fd_c = v2 - c_i * v1
    norms = np.linalg.norm(r2, axis=-1, keepdims=True)
    safe_n = np.where(norms > eps, norms, 1.0)
    ddv_fd_c_norm = np.where(norms > eps, ddv_fd_c / safe_n, 0.0 + 0.0j)
    return {
        "c_i": c_i,
        "ddv_fd_c": ddv_fd_c,
        "ddv_fd_c_norm": ddv_fd_c_norm,
    }


def compute_rho_perp_2d(
    v_f1: np.ndarray,
    v_f2: np.ndarray,
    v_ref_f1: np.ndarray,
    v_ref_f2: np.ndarray,
    *,
    clip_abs: float = 1.2,
    rho_clip: float = 5.0,
    eps: float = 1e-30,
) -> np.ndarray:
    """Compute `[Re(rho_perp), Im(rho_perp)]` dispersion-to-static residual ratio.

    Uses the exact same 4 inference arrays `(v_f1, v_f2, v_ref_f1, v_ref_f2)` as
    `calibrate_ci_complex` (`DUAL_FD_PLUS_ALPHA_V2_RES`):
        w_i    = min(1.0, clip_abs / max(|c_i|, eps))
        v2_res = align_alpha_complex(v_f2, v_ref_f2)
        a      = w_i * v2_res
        b      = w_i * ddv_fd_c
        rho    = <a, b> / max(||a||_2^2, eps)

    Supports 1D `(M,)` -> `(2,)` or 2D `(N, M)` -> `(N, 2)` with per-sample or broadcast refs.
    Exact channel-permutation and global complex scaling/phase-offset invariant on `v_f2`.
    """
    if isinstance(clip_abs, (bool, np.bool_)) or not np.isfinite(float(clip_abs)) or float(clip_abs) <= 0.0:
        raise ValueError(f"clip_abs must be finite and > 0, got {clip_abs!r}")
    if isinstance(rho_clip, (bool, np.bool_)) or not np.isfinite(float(rho_clip)) or float(rho_clip) <= 0.0:
        raise ValueError(f"rho_clip must be finite and > 0, got {rho_clip!r}")

    v1 = np.asarray(v_f1, dtype=np.complex128)
    v2 = np.asarray(v_f2, dtype=np.complex128)
    r1 = np.asarray(v_ref_f1, dtype=np.complex128)
    r2 = np.asarray(v_ref_f2, dtype=np.complex128)
    is_1d = v1.ndim == 1
    if is_1d:
        v1, v2 = v1[None, :], v2[None, :]
    if r1.ndim == 1:
        r1 = r1[None, :]
    if r2.ndim == 1:
        r2 = r2[None, :]
    if v1.shape != v2.shape or r1.shape != r2.shape:
        raise ValueError(
            f"Shape mismatch: v1={v1.shape}, v2={v2.shape}, r1={r1.shape}, r2={r2.shape}"
        )
    if v1.shape[1] != r1.shape[1] or (r1.shape[0] not in (1, v1.shape[0])):
        raise ValueError(
            f"Ref shape {r1.shape} incompatible with measurement shape {v1.shape}"
        )

    cal = calibrate_ci_complex(v1, v2, r1, r2, eps=eps)
    v2_res, _ = align_alpha_complex(v2, r2, normalize=False, eps=eps)
    wi = np.minimum(1.0, float(clip_abs) / np.maximum(np.abs(cal["c_i"]), eps))
    w2 = wi * wi
    den = np.maximum(np.sum(w2 * (v2_res.real ** 2 + v2_res.imag ** 2), axis=1), eps)
    num = np.sum(w2 * np.conj(v2_res) * cal["ddv_fd_c"], axis=1)
    rho = num / den
    out = np.stack(
        [
            np.clip(rho.real, -float(rho_clip), float(rho_clip)),
            np.clip(rho.imag, -float(rho_clip), float(rho_clip)),
        ],
        axis=1,
    )
    return out[0] if is_1d else out
