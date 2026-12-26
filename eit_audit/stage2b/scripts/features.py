"""Stage 2B — Deterministic Feature Extraction Module & Latency Benchmark.

Implements 4 feature families on dimensionless relative boundary difference:
    x = dV / ||v_ref||_2   (shape: (208,), row-major 16 exc x 13 meas verified from pyeit 1.2.4)

NOTE: F2_hankel_svd is a *discrete Hilbert-Hankel / matrix-pencil singularity proxy*
      on the 1D circular boundary sequence (NOT a full 3D D-bar CGO reconstruction).
"""

import time
import numpy as np
from scipy.signal import hilbert


def _safe_entropy_and_eff_rank(s):
    p = s ** 2
    tot = p.sum()
    if tot <= 1e-30:
        return 0.0, 0.0
    p = p / tot
    p = p[p > 1e-30]
    ent = float(-np.sum(p * np.log(p)))
    return ent, float(np.exp(ent))


def _matrix_pencil_poles(U, r=2):
    """ESPRIT / matrix-pencil poles from rank-r left singular subspace U (L x r)."""
    U1 = U[:-1, :r]
    U2 = U[1:, :r]
    try:
        psi = np.linalg.pinv(U1) @ U2
        z = np.linalg.eigvals(psi)
    except np.linalg.LinAlgError:
        z = np.zeros(r, dtype=np.complex128)
    # Sort descending by proximity to unit circle (smallest |1 - |z|| first)
    order = np.argsort(np.abs(1.0 - np.abs(z)))
    z = z[order]
    return z


def extract_f0_norm(X):
    """F0_norm (3 dims): [||x||_2, max|x|, std(x)]."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    l2 = np.linalg.norm(X, axis=1, keepdims=True)
    mx = np.max(np.abs(X), axis=1, keepdims=True)
    sd = np.std(X, axis=1, keepdims=True)
    return np.hstack([l2, mx, sd])


def extract_f1_dv_norm(X):
    """F1_dv_norm (208 dims): full dimensionless relative boundary vector x."""
    return np.atleast_2d(np.asarray(X, dtype=np.float64)).copy()


def extract_f2_single(x):
    """Extract discrete Hilbert-Hankel / matrix-pencil + 16x13 protocol-SVD proxy (32 dims).

    Sub-blocks (32 dims total):
      [0..5]   : Hilbert-Hankel (8x9) top-6 singular values (raw)
      [6..11]  : Hilbert-Hankel (8x9) top-6 normalized singular values (s_k / s_0)
      [12..14] : Hilbert-Hankel ratios & entropy: [s_1/s_0, s_2/s_0, eff_rank]
      [15..20] : Matrix-pencil (r=2) pole features:
                   [rho_0=|1-|z0||, rho_1=|1-|z1||, cos(arg z0), sin(arg z0),
                    log1p(|Im(w0)|), log1p(|Im(w1)|)] where w = i(1+z)/(1-z)
      [21..26] : 16x13 Protocol-matrix SVD top-6 singular values (raw)
      [27..31] : 16x13 Protocol-matrix [s_1/s_0, s_2/s_0, eff_rank, u0_cos, u0_sin]
    """
    out = np.zeros(32, dtype=np.float64)
    norm_x = np.linalg.norm(x)
    if norm_x <= 1e-15 or not np.isfinite(norm_x):
        return out

    # Verified row-major (16 exc, 13 meas)
    M = x.reshape(16, 13)
    # 16-point circular boundary profile (signed mean preserves polarity along e0..e15)
    p = M.mean(axis=1)
    p_norm = np.linalg.norm(p)

    if p_norm > 1e-15:
        z_sig = hilbert(p)  # complex analytic signal, len=16
        L = 8
        K = 16 - L + 1  # 9 -> 8x9 complex Hankel matrix
        H = np.empty((L, K), dtype=np.complex128)
        for i in range(L):
            H[i] = z_sig[i:i + K]
        U, sH, _ = np.linalg.svd(H, full_matrices=False)
        s0 = sH[0] if sH[0] > 1e-15 else 1.0
        out[0:6] = sH[:6]
        out[6:12] = sH[:6] / s0
        _, eff_h = _safe_entropy_and_eff_rank(sH)
        out[12] = sH[1] / s0 if len(sH) > 1 else 0.0
        out[13] = sH[2] / s0 if len(sH) > 2 else 0.0
        out[14] = eff_h

        z_poles = _matrix_pencil_poles(U, r=2)
        out[15] = min(abs(1.0 - abs(z_poles[0])), 10.0)
        out[16] = min(abs(1.0 - abs(z_poles[1])), 10.0)
        ang0 = np.angle(z_poles[0])
        out[17] = np.cos(ang0)
        out[18] = np.sin(ang0)
        for k in range(2):
            denom = 1.0 - z_poles[k]
            if abs(denom) > 1e-6:
                wk = 1j * (1.0 + z_poles[k]) / denom
                out[19 + k] = min(np.log1p(abs(wk.imag)), 15.0)
            else:
                out[19 + k] = 15.0

    # 16x13 protocol-matrix SVD summary
    Um, sM, _ = np.linalg.svd(M, full_matrices=False)
    sm0 = sM[0] if sM[0] > 1e-15 else 1.0
    out[21:27] = sM[:6]
    _, eff_m = _safe_entropy_and_eff_rank(sM)
    out[27] = sM[1] / sm0 if len(sM) > 1 else 0.0
    out[28] = sM[2] / sm0 if len(sM) > 2 else 0.0
    out[29] = eff_m
    # Dominant left-singular vector u0 energy-weighted circular centroid (clockwise e0..e15)
    el_angles = -np.arange(16) * (2.0 * np.pi / 16.0)
    w = Um[:, 0] ** 2
    out[30] = float(np.sum(w * np.cos(el_angles)))
    out[31] = float(np.sum(w * np.sin(el_angles)))

    return np.nan_to_num(out, nan=0.0, posinf=15.0, neginf=-15.0)


def extract_f2_hankel_svd(X):
    """F2_hankel_svd (32 dims): discrete Hilbert-Hankel + matrix-pencil + 16x13 SVD proxy."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    out = np.empty((X.shape[0], 32), dtype=np.float64)
    for i in range(X.shape[0]):
        out[i] = extract_f2_single(X[i])
    return out


def extract_f3_hybrid(X):
    """F3_hybrid (240 dims): concatenation [F1_dv_norm (208), F2_hankel_svd (32)]."""
    f1 = extract_f1_dv_norm(X)
    f2 = extract_f2_hankel_svd(X)
    return np.hstack([f1, f2])


EXTRACTORS = {
    "F0_norm": extract_f0_norm,
    "F1_dv_norm": extract_f1_dv_norm,
    "F2_hankel_svd": extract_f2_hankel_svd,
    "F3_hybrid": extract_f3_hybrid,
}


def benchmark_and_selftest():
    import os
    import pandas as pd

    print("=== FEATURE EXTRACTOR SELF-TEST & ZERO-NAN CHECK ===")
    # Edge case: all-zero frame
    z0 = np.zeros((2, 208), dtype=np.float64)
    for name, fn in EXTRACTORS.items():
        feat = fn(z0)
        assert np.all(np.isfinite(feat)), f"Non-finite on zero input for {name}"
        print(f"  {name:14s}: dim={feat.shape[1]:3d} | zero-input finite=True")

    # Verify on all Stage 2A real-valued splits
    data_dir = "eit_audit/stage2a/data"
    for mode in ["extremity", "cranial"]:
        for sp in ["train", "val", "test_mesh", "test_multi"]:
            d = np.load(os.path.join(data_dir, f"{mode}_{sp}.npz"))
            x = d["dV"].astype(np.float64) / np.linalg.norm(d["V_ref_subj"].astype(np.float64), axis=1, keepdims=True)
            for name, fn in EXTRACTORS.items():
                f = fn(x)
                assert np.all(np.isfinite(f)), f"Non-finite on {mode}_{sp} {name}"
    print("  All 8 Stage 2A splits passed zero-NaN/Inf checks across all 4 feature families.")

    # CPU single-frame extraction latency (median over 500 frames)
    d = np.load(os.path.join(data_dir, "extremity_test_mesh.npz"))
    X = d["dV"][:500].astype(np.float64) / np.linalg.norm(d["V_ref_subj"][:500].astype(np.float64), axis=1, keepdims=True)
    rows = []
    print("\n=== SINGLE-FRAME FEATURE EXTRACTION LATENCY (CPU, median over 500 frames) ===")
    for name, fn in EXTRACTORS.items():
        # Warmup
        _ = fn(X[0:1])
        times_ms = []
        for i in range(500):
            t0 = time.perf_counter()
            _ = fn(X[i:i + 1])
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med = float(np.median(times_ms))
        p95 = float(np.percentile(times_ms, 95))
        dim = fn(X[0:1]).shape[1]
        rows.append({"feature": name, "dim": dim, "median_ms": med, "p95_ms": p95})
        print(f"  {name:14s} (dim={dim:3d}): median={med:.4f} ms/frame | p95={p95:.4f} ms/frame")

    out_csv = "eit_audit/stage2b/results/feature_latency.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    benchmark_and_selftest()
