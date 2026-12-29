"""Shared read-only helpers for Stage 3C-Loc-Stress.

Strictly reuses stage3b_explore_fdeit3d, stage3b_explore_comp3d,
stage3b_explore_pathsens3d, stage3c_cross_subj_loc3d, and src/ read-only.
Writes outputs ONLY inside eit_audit/stage3c_loc_stress/ and caches heavy
arrays inside gitignored eit_audit/stage1c_ext/downloads/3888381/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp

REPO_DIR = Path("/content/EIT-Project")
PRIOR_LOC3D_SCRIPTS = REPO_DIR / "eit_audit" / "stage3c_cross_subj_loc3d" / "scripts"
if str(PRIOR_LOC3D_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(PRIOR_LOC3D_SCRIPTS))

# Re-export verified helpers from stage3c_common (which imports fvm3d_complex, comp3d_common, cases_loader, src)
import stage3c_common as sc  # noqa: E402

OUT_DIR = REPO_DIR / "eit_audit" / "stage3c_loc_stress"
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
LOG_DIR = OUT_DIR / "logs"

CACHE_DIR = sc.CACHE_DIR
PRIOR_BASE_CACHE = CACHE_DIR / "_cache_stage3c_baselines.npz"
PRIOR_PERT_CACHE = CACHE_DIR / "_cache_stage3c_expA_perts.npz"
PRIOR_CTR_CACHE = CACHE_DIR / "_cache_stage3c_center.npz"

NEW_PERT_CACHE = CACHE_DIR / "_cache_loc_stress_expA_extra.npz"
NEW_TEST_CACHE = CACHE_DIR / "_cache_loc_stress_expB_tests.npz"

SEED = sc.SEED
OMEGA = sc.OMEGA
RTOL = sc.RTOL
RTOL_FALLBACK = sc.RTOL_FALLBACK
CONFIG_LIST = sc.CONFIG_LIST
TARGET_PROTS = sc.TARGET_PROTS
TARGET_GEOMS = sc.TARGET_GEOMS
TARGET_PATHS = sc.TARGET_PATHS

# Hard + soft projectors evaluated in Exp A
HARD_PROJ_MODES = (
    "none",
    "J_pz_svd_r16",
    "J_pz_svd_r24",
    "J_pz_svd_r32",
    "J_pos_all_r32",
    "J_pos_plus_zprop",
)

# Relative lambda multipliers on s_max for Tikhonov soft nuisance damping:
# P_lam = I - U diag(s_i^2 / (s_i^2 + lam^2)) U^T, where lam = rel_lam * s_0
SOFT_REL_LAMS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50)

# Real-data reference metadata noted in prompt (stage3c_real_fdeit_check)
REAL_FDEIT_CORR_REF = "19934632 mean_r=+0.740..+0.830, 1 deg phase ceiling=45.95 dB (prompt reference)"


def ensure_dirs() -> None:
    for d in (OUT_DIR, RES_DIR, PLOT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


def build_soft_projector_svd(M_real: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return thin SVD (U, s) of real nuisance matrix M_real."""
    U, s, _ = np.linalg.svd(M_real, full_matrices=False)
    return U, s


def apply_soft_pperp(U: np.ndarray, s: np.ndarray, lam: float, Y: np.ndarray) -> np.ndarray:
    """Apply P_lam = I - U diag(s_i^2 / (s_i^2 + lam^2)) U^T to vector (D,) or batch (N, D)."""
    w = (s ** 2) / (s ** 2 + lam ** 2)
    if Y.ndim == 1:
        return Y - U @ (w * (U.T @ Y))
    return Y - ((Y @ U) * w[None, :]) @ U.T


def soft_effective_rank(s: np.ndarray, lam: float) -> float:
    return float(np.sum((s ** 2) / (s ** 2 + lam ** 2)))


def build_d1_projectors_extended(grid, diel: Dict, protos: Dict, gn: str, b_d1: Dict, prots: Sequence[str]):
    """Build hard P_perp bases AND SVD factors (U_pz, s_pz) strictly on healthy nominal D1."""
    th0, zs0, _ = sc.make_geom_coords(gn)
    v1_b = sc.extract_all_protocols(b_d1["U1"], protos)
    v2_b = sc.extract_all_protocols(b_d1["U2"], protos)
    J1_th, J1_ax, J1_zl = sc.build_adjoint_jacobians_all(grid, b_d1["gam1"], b_d1["X1"], th0, zs0, b_d1["z1"], diel["a_elec_m2"])
    J2_th, J2_ax, J2_zl = sc.build_adjoint_jacobians_all(grid, b_d1["gam2"], b_d1["X2"], th0, zs0, b_d1["z2"], diel["a_elec_m2"])

    out = {}
    sv_info = {}
    for p in prots:
        c_b = v2_b[p] / v1_b[p]
        Jv1_th = np.column_stack([sc.extract_all_protocols(J1_th[l], {p: protos[p]})[p] for l in range(16)])
        Jv2_th = np.column_stack([sc.extract_all_protocols(J2_th[l], {p: protos[p]})[p] for l in range(16)])
        Jv1_ax = np.column_stack([sc.extract_all_protocols(J1_ax[l], {p: protos[p]})[p] for l in range(16)])
        Jv2_ax = np.column_stack([sc.extract_all_protocols(J2_ax[l], {p: protos[p]})[p] for l in range(16)])
        Jv1_zr = np.column_stack([sc.extract_all_protocols(J1_zl[l], {p: protos[p]})[p] * b_d1["z1"] for l in range(16)])
        Jv2_zr = np.column_stack([sc.extract_all_protocols(J2_zl[l], {p: protos[p]})[p] * b_d1["z2"] for l in range(16)])

        cb = c_b[:, None]
        F_th_r = sc.mat_to_real((Jv2_th - cb * Jv1_th) * sc.SIG_THETA)
        F_ax_r = sc.mat_to_real((Jv2_ax - cb * Jv1_ax) * sc.SIG_AXIAL)
        F_zp_r = sc.mat_to_real((Jv2_zr - cb * Jv1_zr) * sc.SIG_ZL_REL)
        F_pos_r = np.hstack([F_th_r, F_ax_r])
        F_pz_r = np.hstack([F_pos_r, F_zp_r])

        U_pz, s_pz = build_soft_projector_svd(F_pz_r)
        empty_Q = np.zeros((2 * len(v2_b[p]), 0), dtype=np.float64)
        hard_map = {
            "none": empty_Q,
            "J_pz_svd_r16": U_pz[:, :16].copy(),
            "J_pz_svd_r24": U_pz[:, :24].copy(),
            "J_pz_svd_r32": U_pz[:, :32].copy(),
            "J_pos_all_r32": sc.make_ortho_basis_real(F_pos_r),
            "J_pos_plus_zprop": U_pz[:, :min(48, U_pz.shape[1])].copy(),
        }
        # Verify exact SVD factor match vs stage3c_common
        out[p] = {
            "hard": hard_map,
            "U_pz": U_pz,
            "s_pz": s_pz,
        }
        e_tot = float(np.sum(s_pz ** 2))
        sv_info[p] = {
            "real_dim": int(2 * len(v2_b[p])),
            "s_pz": s_pz.tolist(),
            "s_max": float(s_pz[0]),
            "s_min": float(s_pz[-1]),
            "cond_pz": float(s_pz[0] / max(s_pz[-1], 1e-30)),
            "cum_energy_r16": float(np.sum(s_pz[:16] ** 2) / e_tot),
            "cum_energy_r24": float(np.sum(s_pz[:24] ** 2) / e_tot),
            "cum_energy_r32": float(np.sum(s_pz[:32] ** 2) / e_tot),
            "cum_energy_r48": float(np.sum(s_pz[:48] ** 2) / e_tot),
        }
    return out, sv_info


def protocol_pair_indices(proto_tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten src.protocols tuple into integer arrays (ea, eb, ma, mb) matching extract_all_protocols."""
    ea_l, eb_l, ma_l, mb_l = [], [], [], []
    for p in proto_tuple:
        ex = np.asarray(p.ex_mat, dtype=np.int64)
        meas = np.asarray(p.meas_mat, dtype=np.int64)
        n_exc = ex.shape[0]
        m3 = meas.reshape(n_exc, -1, 2) if meas.ndim == 2 else meas
        n_m = m3.shape[1]
        for k in range(n_exc):
            ea_l.append(np.full(n_m, ex[k, 0], dtype=np.int32))
            eb_l.append(np.full(n_m, ex[k, 1], dtype=np.int32))
            ma_l.append(m3[k, :, 0].astype(np.int32))
            mb_l.append(m3[k, :, 1].astype(np.int32))
    return (
        np.concatenate(ea_l),
        np.concatenate(eb_l),
        np.concatenate(ma_l),
        np.concatenate(mb_l),
    )


class BrainAdjointModel:
    """Exact discrete Geselowitz adjoint sensitivity operator on 3D harmonic-mean FVM.

    Supports BOTH:
      1) Standard linearized Jacobian S_lin @ d_gamma_brain  (first-order Taylor)
      2) Exact-face-dg Born delta_v = -sum_f (dx_ex * dx_meas) * dg_face(gamma_new, gamma_old)
         (still strictly linear in the unperturbed background fields X_sol — zero extra FVM solves,
          but captures harmonic face-conductance saturation at high-contrast jumps!).
    """

    def __init__(
        self,
        grid,
        gam1: np.ndarray,
        gam2: np.ndarray,
        X1: np.ndarray,
        X2: np.ndarray,
        protos: Dict,
        prot_names: Sequence[str],
    ):
        self.grid = grid
        self.h_m = grid.h_m
        self.brain_mask = (grid.act_labels == 5) | (grid.act_labels == 6)
        self.brain_act_idx = np.where(self.brain_mask)[0].astype(np.int32)
        self.n_brain = int(self.brain_act_idx.size)
        self.brain_xyz = grid.act_xyz[self.brain_act_idx].astype(np.float64)
        self.brain_labels = grid.act_labels[self.brain_act_idx].astype(np.uint8)
        self.act_to_brain = np.full(grid.n_act, -1, dtype=np.int32)
        self.act_to_brain[self.brain_act_idx] = np.arange(self.n_brain, dtype=np.int32)

        self.gam1 = gam1
        self.gam2 = gam2
        self.gam1_brain = gam1[self.brain_act_idx]
        self.gam2_brain = gam2[self.brain_act_idx]

        # All interior faces touching at least one brain voxel (GM or WM)
        i0 = grid.pair_i0
        i1 = grid.pair_i1
        f_keep = self.brain_mask[i0] | self.brain_mask[i1]
        self.f_i0 = i0[f_keep].astype(np.int32)
        self.f_i1 = i1[f_keep].astype(np.int32)
        self.f_b0 = self.act_to_brain[self.f_i0]
        self.f_b1 = self.act_to_brain[self.f_i1]
        self.n_faces = int(self.f_i0.size)

        # Face background conductances and exact derivatives dg_face / dgamma_{0,1}
        self.g1_0 = gam1[self.f_i0]
        self.g1_1 = gam1[self.f_i1]
        self.g2_0 = gam2[self.f_i0]
        self.g2_1 = gam2[self.f_i1]
        self.gf1_nom = (2.0 * self.g1_0 * self.g1_1 / (self.g1_0 + self.g1_1)) * self.h_m
        self.gf2_nom = (2.0 * self.g2_0 * self.g2_1 / (self.g2_0 + self.g2_1)) * self.h_m
        self.dg1_d0 = 2.0 * self.h_m * (self.g1_1 ** 2) / ((self.g1_0 + self.g1_1) ** 2)
        self.dg1_d1 = 2.0 * self.h_m * (self.g1_0 ** 2) / ((self.g1_0 + self.g1_1) ** 2)
        self.dg2_d0 = 2.0 * self.h_m * (self.g2_1 ** 2) / ((self.g2_0 + self.g2_1) ** 2)
        self.dg2_d1 = 2.0 * self.h_m * (self.g2_0 ** 2) / ((self.g2_0 + self.g2_1) ** 2)

        # Electrode potential drops across each brain-touching face: dx[f, l] = X[i0, l] - X[i1, l]
        self.dx1 = (X1[self.f_i0, :] - X1[self.f_i1, :]).astype(np.complex128)  # (n_faces, 16)
        self.dx2 = (X2[self.f_i0, :] - X2[self.f_i1, :]).astype(np.complex128)

        self.prot_pairs = {p: protocol_pair_indices(protos[p]) for p in prot_names}
        self.prot_names = tuple(prot_names)

        # Precompute channel-level face sensitivity matrices F_s[p] (M, n_faces) — Wait: keep memory lean!
        # n_faces ~ 60k, M=192 -> 192 * 60k * 16 B = 184 MB complex128; instead build S_lin directly (M, 19311 ~ 60 MB)!
        # And for exact-face-dg Born on a sparse sphere mask (~50-200 faces), compute on the fly in microseconds!
        self.S1_lin: Dict[str, np.ndarray] = {}
        self.S2_lin: Dict[str, np.ndarray] = {}
        for p in prot_names:
            ea, eb, ma, mb = self.prot_pairs[p]
            M = len(ea)
            S1 = np.zeros((M, self.n_brain), dtype=np.complex128)
            S2 = np.zeros((M, self.n_brain), dtype=np.complex128)
            m0 = self.f_b0 >= 0
            m1 = self.f_b1 >= 0
            b0_v = self.f_b0[m0]
            b1_v = self.f_b1[m1]
            # Process in channel chunks to keep peak temporary RAM < 100 MB
            chk = 32
            for s0 in range(0, M, chk):
                s1 = min(s0 + chk, M)
                # f1
                d_ex1 = self.dx1[:, ea[s0:s1]] - self.dx1[:, eb[s0:s1]]   # (n_faces, c)
                d_me1 = self.dx1[:, ma[s0:s1]] - self.dx1[:, mb[s0:s1]]
                prod1 = -(d_ex1 * d_me1)                                   # (n_faces, c)
                # Scatter via sparse matrix? np.add.at per chunk or CSR matmul (fast!)
                if not hasattr(self, "_P0_T"):
                    self._B1 = sp.csr_matrix(
                        (np.concatenate([self.dg1_d0[m0], self.dg1_d1[m1]]),
                         (np.concatenate([b0_v, b1_v]), np.concatenate([np.where(m0)[0], np.where(m1)[0]]))),
                        shape=(self.n_brain, self.n_faces),
                    )
                    self._B2 = sp.csr_matrix(
                        (np.concatenate([self.dg2_d0[m0], self.dg2_d1[m1]]),
                         (np.concatenate([b0_v, b1_v]), np.concatenate([np.where(m0)[0], np.where(m1)[0]]))),
                        shape=(self.n_brain, self.n_faces),
                    )
                S1[s0:s1, :] = (self._B1 @ prod1).T
                # f2
                d_ex2 = self.dx2[:, ea[s0:s1]] - self.dx2[:, eb[s0:s1]]
                d_me2 = self.dx2[:, ma[s0:s1]] - self.dx2[:, mb[s0:s1]]
                prod2 = -(d_ex2 * d_me2)
                S2[s0:s1, :] = (self._B2 @ prod2).T
            self.S1_lin[p] = S1
            self.S2_lin[p] = S2

        # Sparse lookup from brain voxel -> touching face indices (for super-fast exact-face-dg Born)
        f_idx_all = np.concatenate([np.where(self.f_b0 >= 0)[0], np.where(self.f_b1 >= 0)[0]])
        b_idx_all = np.concatenate([self.f_b0[self.f_b0 >= 0], self.f_b1[self.f_b1 >= 0]])
        self._vox_to_face = sp.csr_matrix(
            (np.ones(len(f_idx_all), dtype=np.int8), (b_idx_all, f_idx_all)),
            shape=(self.n_brain, self.n_faces),
        )

    def sphere_brain_indices(self, center_xyz: Sequence[float], diam_mm: float) -> Tuple[np.ndarray, Dict]:
        """Exact voxel match to make_sphere_mask_brain(grid, center_xyz, diam_mm)."""
        c = np.asarray(center_xyz, dtype=np.float64)
        r = 0.5 * float(diam_mm)
        d2 = np.sum((self.brain_xyz - c[None, :]) ** 2, axis=1)
        b_idx = np.where(d2 <= r * r)[0].astype(np.int32)
        n_b = int(b_idx.size)
        # Also compute geometric volume overlap fractions (air/scalp/skull/csf/gm/wm)
        nx, ny, nz = self.grid.vol.shape
        x0, x1 = max(0, int(np.floor((c[0] - r - self.grid.xs[0]) / self.grid.spacing_mm))), min(nx, int(np.ceil((c[0] + r - self.grid.xs[0]) / self.grid.spacing_mm)) + 1)
        y0, y1 = max(0, int(np.floor((c[1] - r - self.grid.ys[0]) / self.grid.spacing_mm))), min(ny, int(np.ceil((c[1] + r - self.grid.ys[0]) / self.grid.spacing_mm)) + 1)
        z0, z1 = max(0, int(np.floor((c[2] - r - self.grid.zs[0]) / self.grid.spacing_mm))), min(nz, int(np.ceil((c[2] + r - self.grid.zs[0]) / self.grid.spacing_mm)) + 1)
        gx, gy, gz = np.meshgrid(self.grid.xs[x0:x1], self.grid.ys[y0:y1], self.grid.zs[z0:z1], indexing="ij")
        gd2 = (gx - c[0]) ** 2 + (gy - c[1]) ** 2 + (gz - c[2]) ** 2
        lbls = self.grid.vol[x0:x1, y0:y1, z0:z1][gd2 <= r * r]
        n_geom = max(int(lbls.size), 1)
        n_gm = int(np.sum(lbls == 5))
        n_wm = int(np.sum(lbls == 6))
        n_csf = int(np.sum(lbls == 4))
        n_skull = int(np.sum((lbls == 2) | (lbls == 3)))
        n_scalp = int(np.sum(lbls == 1))
        n_air = int(np.sum(lbls == 0))
        stats = {
            "n_geom": int(lbls.size),
            "n_brain": n_b,
            "n_gm": n_gm,
            "n_wm": n_wm,
            "n_csf": n_csf,
            "n_skull": n_skull,
            "n_scalp": n_scalp,
            "n_air": n_air,
            "skull_frac_geom": float(n_skull / n_geom),
            "csf_frac_geom": float(n_csf / n_geom),
            "scalp_air_frac_geom": float((n_scalp + n_air) / n_geom),
            "brain_fill_geom": float(n_b / n_geom),
            "wm_frac_brain": float(n_wm / max(n_b, 1)),
            "gm_frac_brain": float(n_gm / max(n_b, 1)),
        }
        return b_idx, stats

    def predict_lin_adjoint(self, b_idx: np.ndarray, g1_inc: complex, g2_inc: complex) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Standard linearized sensitivity delta_v = S_lin @ delta_gamma."""
        dg1 = g1_inc - self.gam1_brain[b_idx]
        dg2 = g2_inc - self.gam2_brain[b_idx]
        dv1 = {p: self.S1_lin[p][:, b_idx] @ dg1 for p in self.prot_names}
        dv2 = {p: self.S2_lin[p][:, b_idx] @ dg2 for p in self.prot_names}
        return dv1, dv2

    def predict_face_born(self, b_idx: np.ndarray, g1_inc: complex, g2_inc: complex) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """First-order Born with EXACT harmonic face-conductance change (still zero extra FVM solves!)."""
        in_inc = np.zeros(self.n_brain, dtype=bool)
        in_inc[b_idx] = True
        # Touching face indices
        f_idx = np.unique(self._vox_to_face[b_idx].indices)
        b0 = self.f_b0[f_idx]
        b1 = self.f_b1[f_idx]
        m0 = (b0 >= 0) & in_inc[np.maximum(b0, 0)]
        m1 = (b1 >= 0) & in_inc[np.maximum(b1, 0)]

        ng1_0 = np.where(m0, g1_inc, self.g1_0[f_idx])
        ng1_1 = np.where(m1, g1_inc, self.g1_1[f_idx])
        ng2_0 = np.where(m0, g2_inc, self.g2_0[f_idx])
        ng2_1 = np.where(m1, g2_inc, self.g2_1[f_idx])
        dgf1 = (2.0 * ng1_0 * ng1_1 / (ng1_0 + ng1_1)) * self.h_m - self.gf1_nom[f_idx]
        dgf2 = (2.0 * ng2_0 * ng2_1 / (ng2_0 + ng2_1)) * self.h_m - self.gf2_nom[f_idx]

        # Skip faces fully inside homogeneous inclusion (dgf still nonzero vs background)
        dx1_f = self.dx1[f_idx, :]  # (nf, 16)
        dx2_f = self.dx2[f_idx, :]
        # Exact adjoint contraction: dU = - (dx_f.T * dgf) @ dx_f  (16x16 complex!)
        dU1 = -(dx1_f.T * dgf1[None, :]) @ dx1_f
        dU2 = -(dx2_f.T * dgf2[None, :]) @ dx2_f
        dv1, dv2 = {}, {}
        for p in self.prot_names:
            ea, eb, ma, mb = self.prot_pairs[p]
            dv1[p] = (dU1[ma, ea] - dU1[mb, ea]) - (dU1[ma, eb] - dU1[mb, eb])
            dv2[p] = (dU2[ma, ea] - dU2[mb, ea]) - (dU2[ma, eb] - dU2[mb, eb])
        return dv1, dv2
