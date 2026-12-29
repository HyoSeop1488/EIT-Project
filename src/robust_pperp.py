"""Robust nuisance projection, gated z_l(omega) compensation, fault masking & drift mitigation.

Promoted from verified read-only audit scripts in:
  - `eit_audit/stage3b_explore_comp3d/scripts/comp3d_common.py`
  - `eit_audit/stage3c_cross_subj_loc3d/scripts/stage3c_common.py`
  - `eit_audit/stage3c_loc_stress/scripts/loc_stress_common.py`
  - `eit_audit/stage3d_robust_pperp_faults/scripts/{stage3d_common,step1_expA_and_expB,step2_expC_and_expD}.py`

Key verified design rules:
  - Always apply `P_perp` in real-stacked `[Re; Im]` space (beats complex-Hermitian by
    `+7.57..+34.70 pp` on 3D `hem_clot` in `stage3b_explore_comp3d`).
  - Default preset is `"ens_r32"` (`Ens_SVD_r32`, zero z-shift peeking, best `midp_r40`
    retention vs `skull_0.5x` trade-off in `stage3d_robust_pperp_faults`). Use `"ens_r48"`
    when prioritizing maximum skull-mismatch rejection over mid-peripheral retention.
  - Sequential `z_l(omega)` compensation MUST be threshold-gated (`compensate_zl_gated`)
    so estimator noise does not degrade nominal contacts (`Exp B nl_tang_0.25`).
  - Faulty-electrode masking (`build_masked_channel_indices`, `apply_masked_pperp`)
    derives surviving channels dynamically from `src.protocols` and rebuilds `P_perp`
    strictly on surviving rows — NEVER zero channels inside an unmasked projector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import warnings

import numpy as np

from src.protocols import build_protocol_pairs

# Physical nuisance scaling weights matching stage3c / stage3d benchmarks
SIG_THETA_RAD: float = float(np.deg2rad(0.25))  # 0.25 deg tangential jitter [rad]
SIG_AXIAL_MM: float = 0.5                        # 0.5 mm axial displacement [mm]
SIG_ZL_REL: float = 0.05                         # 5% relative z_l perturbation [-]

SUPPORTED_PRESETS: Tuple[str, ...] = (
    "ens_r32",
    "ens_r48",
    "d1_hard_r48",
    "d1_soft_e995",
    "ens_soft_e995",
    "ens_zfd_r48",
)
DEFAULT_PRESET: str = "ens_r32"


# ---------------------------------------------------------------------------
# Real-stacked [Re; Im] helpers
# ---------------------------------------------------------------------------


def to_real(v: np.ndarray) -> np.ndarray:
    """Stack complex vector `(M,)` or batch `(N, M)` into real `[Re; Im]`."""
    arr = np.asarray(v, dtype=np.complex128)
    if arr.ndim == 1:
        return np.concatenate([np.real(arr), np.imag(arr)])
    return np.hstack([np.real(arr), np.imag(arr)])


def from_real(y: np.ndarray) -> np.ndarray:
    """Unstack real `[Re; Im]` vector `(2M,)` or batch `(N, 2M)` back to `complex128`."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even trailing dimension for [Re; Im], got {arr.shape}")
    half = arr.shape[-1] // 2
    return arr[..., :half] + 1j * arr[..., half:]


def mat_to_real(M: np.ndarray) -> np.ndarray:
    """Stack complex Jacobian matrix `(m, k)` into real `(2m, k)` `[Re(M); Im(M)]`."""
    arr = np.asarray(M, dtype=np.complex128)
    return np.vstack([np.real(arr), np.imag(arr)])


def build_nuisance_matrix_real(
    J1_th: np.ndarray,
    J1_ax: np.ndarray,
    J1_zl: np.ndarray,
    J2_th: np.ndarray,
    J2_ax: np.ndarray,
    J2_zl: np.ndarray,
    v1_base: np.ndarray,
    v2_base: np.ndarray,
    z1_nom: complex | Sequence[complex],
    z2_nom: complex | Sequence[complex],
    *,
    ch_mask: Optional[np.ndarray] = None,
    sig_theta_rad: float = SIG_THETA_RAD,
    sig_axial_mm: float = SIG_AXIAL_MM,
    sig_zl_rel: float = SIG_ZL_REL,
) -> np.ndarray:
    """Assemble real-stacked `[F_th, F_ax, F_zp]` nuisance Jacobian matrix `(2M_s, 3L)`.

    Each input `J*` has shape `(M, L)` (channel-extracted column Jacobians). When
    `ch_mask` is supplied, all rows are restricted to surviving channels *before*
    constructing `c_b = v2_base / v1_base` and stacking `[Re; Im]`.
    """
    v1 = np.asarray(v1_base, dtype=np.complex128)
    v2 = np.asarray(v2_base, dtype=np.complex128)
    J1t, J1a, J1z = np.asarray(J1_th, np.complex128), np.asarray(J1_ax, np.complex128), np.asarray(J1_zl, np.complex128)
    J2t, J2a, J2z = np.asarray(J2_th, np.complex128), np.asarray(J2_ax, np.complex128), np.asarray(J2_zl, np.complex128)

    n_el = J1t.shape[1]
    z1_v = np.full(n_el, z1_nom, dtype=np.complex128) if np.ndim(z1_nom) == 0 else np.asarray(z1_nom, dtype=np.complex128)
    z2_v = np.full(n_el, z2_nom, dtype=np.complex128) if np.ndim(z2_nom) == 0 else np.asarray(z2_nom, dtype=np.complex128)

    J1zr = J1z * z1_v[None, :]
    J2zr = J2z * z2_v[None, :]

    if ch_mask is not None:
        mk = np.asarray(ch_mask, dtype=bool)
        v1 = v1[mk]
        v2 = v2[mk]
        J1t, J1a, J1zr = J1t[mk], J1a[mk], J1zr[mk]
        J2t, J2a, J2zr = J2t[mk], J2a[mk], J2zr[mk]

    c_b = (v2 / v1)[:, None]
    F_th_r = mat_to_real((J2t - c_b * J1t) * float(sig_theta_rad))
    F_ax_r = mat_to_real((J2a - c_b * J1a) * float(sig_axial_mm))
    F_zp_r = mat_to_real((J2zr - c_b * J1zr) * float(sig_zl_rel))
    return np.hstack([F_th_r, F_ax_r, F_zp_r])


# ---------------------------------------------------------------------------
# Hard & soft real-stacked nuisance projectors
# ---------------------------------------------------------------------------


def soft_effective_rank(s_vals: np.ndarray, lam: float) -> float:
    """Effective rank `sum_i s_i^2 / (s_i^2 + lam^2)` of Tikhonov soft projector."""
    s2 = np.asarray(s_vals, dtype=np.float64) ** 2
    return float(np.sum(s2 / (s2 + float(lam) ** 2)))


def tune_soft_lambda(
    s_vals: np.ndarray,
    target_supp_frac: float = 0.995,
) -> Tuple[float, float, float]:
    """Return `(lam, rel_lam, eff_rank)` giving largest `lam` with nuisance suppression >= `target_supp_frac`."""
    s = np.asarray(s_vals, dtype=np.float64)
    s2 = s ** 2
    e_tot = float(np.sum(s2))
    if e_tot <= 0.0:
        return 0.0, 0.0, 0.0
    s_max = float(s[0])
    grid = np.logspace(-5, np.log10(2.0), 4000) * s_max
    best = (float(grid[0]), float(grid[0] / s_max), soft_effective_rank(s, float(grid[0])))
    for lam in grid:
        res_frac = (lam ** 2) / (s2 + lam ** 2)
        e_res = float(np.sum((res_frac ** 2) * s2))
        supp = 1.0 - e_res / max(e_tot, 1e-30)
        if supp >= target_supp_frac:
            best = (float(lam), float(lam / s_max), soft_effective_rank(s, float(lam)))
    return best


@dataclass
class ProjectorSpec:
    """Real-stacked nuisance projector (`hard`: `I - U_r U_r^T`, `soft`: Tikhonov-damped SVD)."""

    name: str
    kind: str                 # "hard" or "soft"
    U: np.ndarray             # (2M, r) orthonormal columns
    s: np.ndarray             # (r,) singular values (used for soft)
    lam: float                # Tikhonov damping parameter (0.0 for hard)
    eff_rank: float
    family: str

    @property
    def real_dim(self) -> int:
        return int(self.U.shape[0])

    def apply(self, y: np.ndarray) -> np.ndarray:
        """Apply `P_perp` to real `[Re; Im]` or complex array (`(D,)` or `(N, D)`).

        Always returns real `[Re; Im]` array of shape `(2M,)` or `(N, 2M)`.
        """
        arr = np.asarray(y)
        Y = to_real(arr) if np.iscomplexobj(arr) else np.asarray(arr, dtype=np.float64)
        if self.U.shape[1] == 0:
            return Y.copy()
        if Y.shape[-1] != self.U.shape[0]:
            raise ValueError(f"Input dim {Y.shape[-1]} != projector dim {self.U.shape[0]}")
        if self.kind == "hard":
            if Y.ndim == 1:
                return Y - self.U @ (self.U.T @ Y)
            return Y - (Y @ self.U) @ self.U.T
        if self.kind == "soft":
            s2 = self.s ** 2
            w = s2 / (s2 + self.lam ** 2)
            if Y.ndim == 1:
                return Y - self.U @ (w * (self.U.T @ Y))
            return Y - ((Y @ self.U) * w[None, :]) @ self.U.T
        raise ValueError(f"Unknown projector kind: {self.kind!r}")

    def as_matrix(self) -> np.ndarray:
        """Materialize explicit symmetric `(2M, 2M)` projector matrix (useful for small tests/checks)."""
        d = self.U.shape[0]
        I = np.eye(d, dtype=np.float64)
        if self.U.shape[1] == 0:
            return I
        if self.kind == "hard":
            return I - self.U @ self.U.T
        if self.kind == "soft":
            s2 = self.s ** 2
            w = s2 / (s2 + self.lam ** 2)
            return I - (self.U * w[None, :]) @ self.U.T
        raise ValueError(f"Unknown projector kind: {self.kind!r}")


def build_robust_pperp(
    F_d1: np.ndarray,
    preset: str = DEFAULT_PRESET,
    *,
    F_skull_low: Optional[np.ndarray] = None,
    F_skull_high: Optional[np.ndarray] = None,
    F_z_minus_drift: Optional[np.ndarray] = None,
    target_supp_frac: float = 0.995,
) -> ProjectorSpec:
    """Build real-stacked nuisance projector for a named `stage3d_robust_pperp_faults` preset.

    Supported presets:
      - `"ens_r32"` (DEFAULT): `Ens_SVD_r32` from `[F_d1, F_skull_low, F_skull_high] / sqrt(3)`.
        Zero z-shift peeking; best `midp_r40` retention vs `skull_0.5x` trade-off.
      - `"ens_r48"`: `Ens_SVD_r48` high-rejection preset for skull-mismatch-dominated regimes.
      - `"d1_hard_r48"`: `D1_hard_r48` (nominal `D1` only).
      - `"d1_soft_e995"`: `D1_soft_e995` (Tikhonov-damped `D1` at `target_supp_frac=0.995`).
      - `"ens_soft_e995"`: `Ens_soft_e995` (Tikhonov-damped ensemble at `target_supp_frac=0.995`).
      - `"ens_zfd_r48"`: `EnsZFD_SVD_r48`, appending caller-supplied `F_z_minus_drift`
        (e.g., `F_pz(ring_z_minus4mm) - F_pz(D1)`). Raises `ValueError` if not provided.
    """
    Fd = np.asarray(F_d1, dtype=np.float64)
    if Fd.ndim != 2:
        raise ValueError(f"Expected 2D nuisance matrix F_d1, got shape {Fd.shape}")

    if preset in ("d1_hard_r48", "d1_soft_e995"):
        U, s, _ = np.linalg.svd(Fd, full_matrices=False)
        if preset == "d1_hard_r48":
            r = min(48, U.shape[1])
            return ProjectorSpec(preset, "hard", U[:, :r].copy(), s[:r].copy(), 0.0, float(r), "D1_only")
        lam, _, er = tune_soft_lambda(s, target_supp_frac=target_supp_frac)
        return ProjectorSpec(preset, "soft", U, s, lam, er, "D1_only")

    if preset in ("ens_r32", "ens_r48", "ens_soft_e995", "ens_zfd_r48"):
        if F_skull_low is None or F_skull_high is None:
            raise ValueError(
                f"Preset {preset!r} requires both F_skull_low and F_skull_high nuisance matrices"
            )
        Fl = np.asarray(F_skull_low, dtype=np.float64)
        Fh = np.asarray(F_skull_high, dtype=np.float64)
        if Fl.shape[0] != Fd.shape[0] or Fh.shape[0] != Fd.shape[0]:
            raise ValueError("Ensemble nuisance matrices must share the same row count (2M)")

        if preset == "ens_zfd_r48":
            if F_z_minus_drift is None:
                raise ValueError(
                    "Preset 'ens_zfd_r48' requires explicit caller-supplied F_z_minus_drift "
                    "(e.g., F_pz(ring_z_minus4mm) - F_pz(D1))"
                )
            Fz = np.asarray(F_z_minus_drift, dtype=np.float64)
            if Fz.shape[0] != Fd.shape[0]:
                raise ValueError("F_z_minus_drift must share the same row count (2M) as F_d1")
            F_mat = np.hstack([Fd, Fl, Fh, Fz]) / np.sqrt(4.0)
            U, s, _ = np.linalg.svd(F_mat, full_matrices=False)
            r = min(48, U.shape[1])
            return ProjectorSpec(preset, "hard", U[:, :r].copy(), s[:r].copy(), 0.0, float(r), "Ens_plus_zFD")

        F_mat = np.hstack([Fd, Fl, Fh]) / np.sqrt(3.0)
        U, s, _ = np.linalg.svd(F_mat, full_matrices=False)
        if preset == "ens_r32":
            r = min(32, U.shape[1])
            return ProjectorSpec(preset, "hard", U[:, :r].copy(), s[:r].copy(), 0.0, float(r), "Ens_noZ")
        if preset == "ens_r48":
            r = min(48, U.shape[1])
            return ProjectorSpec(preset, "hard", U[:, :r].copy(), s[:r].copy(), 0.0, float(r), "Ens_noZ")
        lam, _, er = tune_soft_lambda(s, target_supp_frac=target_supp_frac)
        return ProjectorSpec(preset, "soft", U, s, lam, er, "Ens_noZ")

    raise ValueError(f"Unknown projector preset {preset!r}; expected one of {SUPPORTED_PRESETS}")


# ---------------------------------------------------------------------------
# Threshold-gated sequential z_l(omega) compensation
# ---------------------------------------------------------------------------


def compensate_zl_gated(
    v1_obs: np.ndarray,
    v2_obs: np.ndarray,
    v1_ref: np.ndarray,
    v2_ref: np.ndarray,
    z1_hat: Sequence[complex],
    z2_hat: Sequence[complex],
    z1_nom: complex | Sequence[complex],
    z2_nom: complex | Sequence[complex],
    J1_zl: np.ndarray,
    J2_zl: np.ndarray,
    projector: Optional[ProjectorSpec] = None,
    *,
    delta_z_thresh: float = 0.05,
    eps: float = 1e-30,
) -> Dict:
    """Threshold-gated sequential `z_l(omega)` compensation (`c_i(z_hat) -> P_perp`).

    Applies linearized `c_i(z_hat) = v2_model(z_hat) / v1_model(z_hat)` update ONLY when
    the maximum relative contact-impedance shift across electrodes/frequencies meets or
    exceeds `delta_z_thresh` (default `0.05` = 5%). Below threshold, the nominal `c_i`
    is preserved verbatim to avoid estimator-noise degradation on nominal contacts
    (observed in `stage3d_robust_pperp_faults` Exp B `nl_tang_0.25`).
    """
    v1 = np.asarray(v1_obs, dtype=np.complex128)
    v2 = np.asarray(v2_obs, dtype=np.complex128)
    r1 = np.asarray(v1_ref, dtype=np.complex128)
    r2 = np.asarray(v2_ref, dtype=np.complex128)
    zh1 = np.asarray(z1_hat, dtype=np.complex128)
    zh2 = np.asarray(z2_hat, dtype=np.complex128)
    n_el = zh1.shape[0]
    zn1 = np.full(n_el, z1_nom, dtype=np.complex128) if np.ndim(z1_nom) == 0 else np.asarray(z1_nom, dtype=np.complex128)
    zn2 = np.full(n_el, z2_nom, dtype=np.complex128) if np.ndim(z2_nom) == 0 else np.asarray(z2_nom, dtype=np.complex128)

    rel_dz1 = np.abs(zh1 - zn1) / np.maximum(np.abs(zn1), eps)
    rel_dz2 = np.abs(zh2 - zn2) / np.maximum(np.abs(zn2), eps)
    max_rel_dz = float(max(np.max(rel_dz1), np.max(rel_dz2)))

    applied = max_rel_dz >= float(delta_z_thresh)
    if applied:
        v1_hat = r1 + np.asarray(J1_zl, dtype=np.complex128) @ (zh1 - zn1)
        v2_hat = r2 + np.asarray(J2_zl, dtype=np.complex128) @ (zh2 - zn2)
        safe_v1h = np.where(np.abs(v1_hat) > eps, v1_hat, 1.0 + 0.0j)
        c_used = np.where(np.abs(v1_hat) > eps, v2_hat / safe_v1h, 0.0 + 0.0j)
    else:
        safe_r1 = np.where(np.abs(r1) > eps, r1, 1.0 + 0.0j)
        c_used = np.where(np.abs(r1) > eps, r2 / safe_r1, 0.0 + 0.0j)

    ddv_fd_c = v2 - c_used * v1
    proj_real = projector.apply(ddv_fd_c) if projector is not None else to_real(ddv_fd_c)
    return {
        "applied": applied,
        "max_rel_dz": max_rel_dz,
        "c_used": c_used,
        "ddv_fd_c": ddv_fd_c,
        "projected_real": proj_real,
    }


# ---------------------------------------------------------------------------
# Dynamic faulty-electrode masking & cleanly rebuilt masked P_perp
# ---------------------------------------------------------------------------


def build_masked_channel_indices(
    proto_name: str,
    bad_electrodes: int | Sequence[int],
    n_el: int = 16,
    rel_order: bool = False,
) -> np.ndarray:
    """Return boolean mask `(M,)` of surviving channels NOT touching any `bad_electrodes`.

    Derived dynamically from `src.protocols.build_protocol_pairs` — never hardcodes
    counts (for single bad electrode `e0`, yields `72/96` on `opp_unique_d8` and
    `144/192` on `skip5_d6`).
    """
    bad_set = {int(bad_electrodes)} if np.ndim(bad_electrodes) == 0 else {int(e) for e in bad_electrodes}
    for e in bad_set:
        if e < 0 or e >= n_el:
            raise ValueError(f"Electrode index {e} out of range [0, {n_el - 1}]")
    pairs = build_protocol_pairs(proto_name, n_el=n_el, rel_order=rel_order)
    touch = (
        np.isin(pairs[:, 0], list(bad_set))
        | np.isin(pairs[:, 1], list(bad_set))
        | np.isin(pairs[:, 2], list(bad_set))
        | np.isin(pairs[:, 3], list(bad_set))
    )
    return ~touch


def apply_masked_pperp(
    ddv_complex: np.ndarray,
    proto_name: str,
    bad_electrodes: int | Sequence[int],
    F_d1_full: np.ndarray,
    *,
    preset: str = DEFAULT_PRESET,
    n_el: int = 16,
    rel_order: bool = False,
    F_skull_low_full: Optional[np.ndarray] = None,
    F_skull_high_full: Optional[np.ndarray] = None,
    F_z_minus_drift_full: Optional[np.ndarray] = None,
    max_rank: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, ProjectorSpec]:
    """Mask faulty electrodes AND rebuild `P_perp` strictly on surviving channels.

    Never zeros channels inside an unmasked projector.
    Returns `(projected_real, ch_mask, masked_projector)`.
    """
    ch_mask = build_masked_channel_indices(proto_name, bad_electrodes, n_el=n_el, rel_order=rel_order)
    m_tot = int(ch_mask.size)
    row_mask = np.concatenate([ch_mask, ch_mask])

    def _slice(F: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if F is None:
            return None
        F_arr = np.asarray(F, dtype=np.float64)
        if F_arr.shape[0] != 2 * m_tot:
            raise ValueError(f"Expected {2 * m_tot} rows in full nuisance matrix, got {F_arr.shape[0]}")
        return F_arr[row_mask, :]

    proj = build_robust_pperp(
        _slice(F_d1_full),  # type: ignore[arg-type]
        preset=preset,
        F_skull_low=_slice(F_skull_low_full),
        F_skull_high=_slice(F_skull_high_full),
        F_z_minus_drift=_slice(F_z_minus_drift_full),
    )
    if max_rank is not None and proj.kind == "hard" and proj.U.shape[1] > max_rank:
        proj = ProjectorSpec(
            name=f"{proj.name}_r{max_rank}",
            kind="hard",
            U=proj.U[:, :max_rank].copy(),
            s=proj.s[:max_rank].copy(),
            lam=0.0,
            eff_rank=float(max_rank),
            family=proj.family,
        )

    arr = np.asarray(ddv_complex, dtype=np.complex128)
    ddv_m = arr[ch_mask] if arr.ndim == 1 else arr[:, ch_mask]
    return proj.apply(ddv_m), ch_mask, proj


# ---------------------------------------------------------------------------
# Huber L1/L2 IRLS robust nuisance fit & outlier detection
# ---------------------------------------------------------------------------


def huber_irls_fit(
    Q: np.ndarray,
    y: np.ndarray,
    n_iter: int = 15,
    k_huber: float = 1.345,
    reg: float = 1e-12,
    tol: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robust Huber `L1/L2` IRLS projection of `y` onto `Q^perp` (MAD scale floor).

    Returns `(r_final, c_hat, w_final)` where `r_final = y - Q @ c_hat`.
    """
    Q_arr = np.asarray(Q, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = y_arr.shape[0]
    if Q_arr.shape[1] == 0:
        return y_arr.copy(), np.zeros(0, dtype=np.float64), np.ones(n, dtype=np.float64)

    w = np.ones(n, dtype=np.float64)
    c = np.zeros(Q_arr.shape[1], dtype=np.float64)
    eye_reg = float(reg) * np.eye(Q_arr.shape[1], dtype=np.float64)
    norm_floor = 1e-10 * float(np.linalg.norm(y_arr)) / np.sqrt(max(n, 1))

    for _ in range(int(n_iter)):
        Qw = Q_arr * w[:, None]
        c = np.linalg.solve(Qw.T @ Q_arr + eye_reg, Qw.T @ y_arr)
        r = y_arr - Q_arr @ c
        mad = float(np.median(np.abs(r)))
        scale = max(1.4826 * mad, norm_floor, 1e-18)
        delta = float(k_huber) * scale
        abs_r = np.abs(r)
        w_new = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-30))
        if float(np.max(np.abs(w_new - w))) < float(tol):
            w = w_new
            break
        w = w_new

    r_final = y_arr - Q_arr @ c
    return r_final, c, w


def detect_channel_outliers(w_real: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert real-stacked `[Re; Im]` Huber weights `(2M,)` into boolean outlier mask `(M,)`."""
    w = np.asarray(w_real, dtype=np.float64)
    if w.ndim != 1 or w.size % 2 != 0:
        raise ValueError(f"Expected 1D even-length Huber weights (2M,), got shape {w.shape}")
    half = w.size // 2
    w_ch = np.minimum(w[:half], w[half:])
    return w_ch < float(threshold)


# ---------------------------------------------------------------------------
# Single-frame global belt-angle estimator (U_ref linearized Jacobian LS)
# ---------------------------------------------------------------------------


def estimate_belt_angle_uref_ls(
    v_obs: np.ndarray,
    v_ref: np.ndarray,
    J_belt_deg: np.ndarray,
    *,
    eps: float = 1e-30,
) -> float:
    """Estimate global azimuthal belt rotation `delta_theta` [deg] via linearized `U_ref` LS.

    Computes `Re(<J_belt_deg, v_obs - v_ref>) / Re(<J_belt_deg, J_belt_deg>)` matching
    `stage3d_robust_pperp_faults` `Uref_100k_LS` (`0.028–0.203 deg` error on `±1.5/3.0 deg`).

    WARNING: For `|delta_theta| >= 1.5 deg`, 1-step linear `c_hat` leaves `0.047–0.162%`
    residual (`SAR 0.16–0.60`); large shifts require nonlinear re-solve or LUT lookup,
    NOT 1-step linear `c_hat` compensation.
    """
    dv = np.asarray(v_obs, dtype=np.complex128) - np.asarray(v_ref, dtype=np.complex128)
    j = np.asarray(J_belt_deg, dtype=np.complex128)
    denom = float(np.real(np.vdot(j, j)))
    if denom <= eps:
        return 0.0
    return float(np.real(np.vdot(j, dv)) / denom)


# ---------------------------------------------------------------------------
# Additive correlated drift mitigation helpers
# ---------------------------------------------------------------------------


def rank1_detrend(
    X: np.ndarray,
    *,
    u_axis: Optional[np.ndarray] = None,
    cal_frames: Optional[np.ndarray] = None,
    allow_blind_batch_svd: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blind rank-1 spatial drift projection `X - <X, u> u` (default additive-drift mitigator).

    Validated across `opp_unique_d8` & `skip5_d6` (`test_ID`/`test_OOD`, `70/75 dB`) on
    `smooth_dipole_drift` in `stage3d_robust_pperp_faults` Exp D (holding `AUROC` near-flat
    from `alpha=0` to `alpha=4x` where `cm_remove` degrades sharply).

    WARNING (Opsi B/C lesion-dipole trap): Calling `rank1_detrend(X)` with BOTH
    `u_axis=None` and `cal_frames=None` on a batch containing lesions lets SVD lock onto
    the lesion-dipole axis (`|cos(u_bl, u_true)|=0.007-0.142` on `75 dB post_pperp
    test_OOD_thick`), collapsing `2-class` balanced accuracy to `~0.50` (`0.500-0.525`)
    and `AUROC` to `0.58-0.72` at `alpha=0..4x`. Always pass `u_axis` or disjoint
    drift-dominated `cal_frames` (`K >= 8` null frames).

    Drift axis priority:
      1. Caller-supplied `u_axis` (real unit vector of shape `(M,)`).
      2. Leading right singular vector of `[Re(cal_frames); Im(cal_frames)]`.
      3. Leading right singular vector of `[Re(X); Im(X)]` (requires batch `N >= 2`;
         emits `UserWarning`, or raises `ValueError` when `allow_blind_batch_svd=False`).

    Returns `(X_detrended, u_unit)`.
    """
    arr = np.asarray(X)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    is_cplx = np.iscomplexobj(X2)

    if u_axis is not None:
        u = np.asarray(u_axis, dtype=np.float64).reshape(-1)
    elif cal_frames is not None:
        C = np.atleast_2d(np.asarray(cal_frames))
        M_svd = np.vstack([np.real(C), np.imag(C)]) if np.iscomplexobj(C) else C.astype(np.float64)
        _, _, vh = np.linalg.svd(M_svd, full_matrices=False)
        u = vh[0].astype(np.float64)
    else:
        if not allow_blind_batch_svd:
            raise ValueError(
                "rank1_detrend blind batch SVD disabled; pass u_axis or disjoint null cal_frames (K >= 8)."
            )
        if X2.shape[0] < 2:
            raise ValueError("rank1_detrend requires u_axis, cal_frames, or batch size N >= 2")
        warnings.warn(
            "rank1_detrend called without u_axis/cal_frames; blind SVD may remove lesion-dipole signal.",
            UserWarning,
            stacklevel=2,
        )
        M_svd = np.vstack([np.real(X2), np.imag(X2)]) if is_cplx else X2.astype(np.float64)
        _, _, vh = np.linalg.svd(M_svd, full_matrices=False)
        u = vh[0].astype(np.float64)

    unorm = float(np.linalg.norm(u))
    if unorm <= 1e-30:
        return arr.copy(), np.zeros_like(u)
    u_unit = u / unorm
    proj = (X2 @ u_unit)[:, None] * u_unit[None, :]
    out = X2 - proj
    return (out[0] if is_1d else out), u_unit


def cm_remove(X: np.ndarray) -> np.ndarray:
    """Per-frame channel mean subtraction (kept for ablation/comparison against `rank1_detrend`)."""
    arr = np.asarray(X)
    return arr - np.mean(arr, axis=-1, keepdims=True)


def ols_linear_detrend_t0(X_seq: np.ndarray) -> np.ndarray:
    """Recover drift-free `t=0` intercept via OLS linear detrend across `K` frames.

    Expects `X_seq` shaped `(K, M)` or `(N, K, M)` (real or complex), where a constant
    signal sits under a linear ramp drift `b * t` over `t = linspace(0, 1, K)`.

    NOTE: OLS `t=0` extrapolation carries a variance penalty vs simple `K`-frame averaging.
    At `K=8`, the theoretical variance factor is `2*(2K-1)/(K+1) = 30/9 = 3.3333x`
    (`+5.23 dB` noise penalty, verified empirically in `stage3d_robust_pperp_faults` Exp D).
    """
    arr = np.asarray(X_seq)
    if arr.ndim == 2:
        K = arr.shape[0]
        if K < 2:
            raise ValueError(f"ols_linear_detrend_t0 requires K >= 2 frames, got K={K}")
        t = np.linspace(0.0, 1.0, K)
        t_mean = float(t.mean())
        tc = t - t_mean
        denom = float(np.sum(tc ** 2))
        y_mean = np.mean(arr, axis=0)
        slope = np.sum(arr * tc[:, None], axis=0) / denom
        return y_mean - slope * t_mean
    if arr.ndim == 3:
        K = arr.shape[1]
        if K < 2:
            raise ValueError(f"ols_linear_detrend_t0 requires K >= 2 frames, got K={K}")
        t = np.linspace(0.0, 1.0, K)
        t_mean = float(t.mean())
        tc = t - t_mean
        denom = float(np.sum(tc ** 2))
        y_mean = np.mean(arr, axis=1)
        slope = np.sum(arr * tc[None, :, None], axis=1) / denom
        return y_mean - slope * t_mean
    raise ValueError(f"Expected 2D (K, M) or 3D (N, K, M) array, got shape {arr.shape}")
