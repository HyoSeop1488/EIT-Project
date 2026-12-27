"""Fast local CPU unit tests for promoted Poin 5 modules (`src/fvm3d_cem.py`, `src/robust_pperp.py`).

Uses stdlib `unittest` (zero extra dependencies) and runs in a few seconds with no
251 MB head-mesh download required. Run via:
    ./.venv_eit/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib
import unittest

import numpy as np
import scipy.sparse.linalg as spla

from src.fvm3d_cem import (
    BrainAdjointModel,
    admittivity,
    assemble_fvm_cem_complex,
    build_adjoint_jacobians_all,
    build_fvm_grid,
    build_protocols,
    build_smooth_electrodes,
    check_symmetry,
    compute_fd_metrics,
    extract_all_protocols,
    make_g2a_coords,
    make_sphere_mask_brain,
    solve_all_electrodes_fvm3d,
)
from src.robust_pperp import (
    ProjectorSpec,
    apply_masked_pperp,
    build_masked_channel_indices,
    build_nuisance_matrix_real,
    build_robust_pperp,
    cm_remove,
    compensate_zl_gated,
    detect_channel_outliers,
    estimate_belt_angle_uref_ls,
    huber_irls_fit,
    ols_linear_detrend_t0,
    rank1_detrend,
)


def _make_synthetic_box_8x8x8():
    """Create a 2-region 8x8x8 complex voxel box (outer shell=1, inner core=6)."""
    coords = (np.arange(8, dtype=np.float64) - 3.5) * 4.0  # -14 .. +14 mm (4 mm spacing)
    vol = np.ones((8, 8, 8), dtype=np.uint8)
    vol[2:6, 2:6, 2:6] = 6  # inner brain-like region
    grid = build_fvm_grid(vol, coords, coords, coords, iz_belt=4, center_xy=(0.0, 0.0))
    return grid


class TestFVM3DCEM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = _make_synthetic_box_8x8x8()
        cls.th, cls.zs, _ = make_g2a_coords(n_el=16, z_lower_mm=-4.0, z_upper_mm=4.0)
        cls.patches, cls.pinfo = build_smooth_electrodes(
            cls.grid, cls.th, cls.zs, sigma_t_mm=4.0, sigma_z_mm=4.0, a_elec_m2=1.0e-4
        )
        cls.protos = build_protocols(("opp_unique_d8", "skip5_d6"), n_el=16)

        f1, f2 = 10_000.0, 100_000.0
        cls.f1, cls.f2 = f1, f2
        cls.z1 = 0.042 - 0.043j
        cls.z2 = 0.0096 - 0.0026j

        cls.gam1 = np.where(
            cls.grid.act_labels == 6,
            admittivity(0.10, 15000.0, f1),
            admittivity(0.25, 25000.0, f1),
        ).astype(np.complex128)
        cls.gam2 = np.where(
            cls.grid.act_labels == 6,
            admittivity(0.12, 3000.0, f2),
            admittivity(0.32, 8000.0, f2),
        ).astype(np.complex128)

        cls.A1 = assemble_fvm_cem_complex(cls.grid, cls.gam1, cls.patches, cls.z1, check_sym=True)
        cls.A2 = assemble_fvm_cem_complex(cls.grid, cls.gam2, cls.patches, cls.z2, check_sym=True)
        cls.U1, cls.X1, cls.st1 = solve_all_electrodes_fvm3d(
            cls.A1, cls.grid.n_act, L=16, omega=1.55, rtol=1e-13, batch_size=8
        )
        cls.U2, cls.X2, cls.st2 = solve_all_electrodes_fvm3d(
            cls.A2, cls.grid.n_act, L=16, omega=1.55, rtol=1e-13, batch_size=8
        )

    def test_complex_symmetry_exact(self):
        self.assertEqual(check_symmetry(self.A1), 0.0)
        self.assertEqual(check_symmetry(self.A2), 0.0)
        # Verify genuinely non-Hermitian (imag part nonzero)
        self.assertGreater(float(np.max(np.abs(self.A1.data.imag))), 0.0)
        self.assertGreater(float(np.max(np.abs(self.A2.data.imag))), 0.0)

    def test_ssor_cocg_matches_spsolve(self):
        dim = self.grid.n_act + 16
        B = np.zeros((dim, 16), dtype=np.complex128)
        for a in range(16):
            B[self.grid.n_act :, a] = -1.0 / 16.0
            B[self.grid.n_act + a, a] += 1.0
        X_ref = spla.spsolve(self.A2.tocsc(), B)
        rel_err = float(np.linalg.norm(self.X2 - X_ref) / np.linalg.norm(X_ref))
        self.assertLess(rel_err, 1e-9)
        self.assertLess(self.st2["max_rel_res"], 1e-11)

    def test_reciprocity_conservation_and_batched_protocols(self):
        self.assertLess(self.st1["recip_err"], 1e-12)
        self.assertLess(self.st2["recip_err"], 1e-12)
        self.assertLess(self.st1["conservation_err"], 1e-12)
        self.assertLess(self.st2["conservation_err"], 1e-12)
        rel_gauge1 = self.st1["gauge_err"] / float(np.max(np.abs(self.U1)))
        rel_gauge2 = self.st2["gauge_err"] / float(np.max(np.abs(self.U2)))
        self.assertLess(rel_gauge1, 1e-12)
        self.assertLess(rel_gauge2, 1e-12)

        v1 = extract_all_protocols(self.U1, self.protos)
        v2 = extract_all_protocols(self.U2, self.protos)
        self.assertEqual(v1["opp_unique_d8"].shape, (96,))
        self.assertEqual(v1["skip5_d6"].shape, (192,))
        self.assertEqual(v2["opp_unique_d8"].shape, (96,))
        self.assertEqual(v2["skip5_d6"].shape, (192,))

    def test_mw_born_sign_and_accuracy_vs_slin(self):
        bm = BrainAdjointModel(
            self.grid,
            self.gam1,
            self.gam2,
            self.X1,
            self.X2,
            self.protos,
            ("opp_unique_d8", "skip5_d6"),
            roi_labels=(6,),
        )
        b_idx = bm.sphere_brain_indices((0.0, 0.0, 0.0), diam_mm=8.0)
        self.assertGreater(len(b_idx), 0)

        # High-contrast conductive inclusion inside region 6
        g1_inc = admittivity(0.50, 20000.0, self.f1)
        g2_inc = admittivity(0.55, 6000.0, self.f2)
        mask = make_sphere_mask_brain(self.grid, (0.0, 0.0, 0.0), 8.0, brain_labels=(6,))
        g1_nl = self.gam1.copy()
        g2_nl = self.gam2.copy()
        g1_nl[mask] = g1_inc
        g2_nl[mask] = g2_inc

        A2_nl = assemble_fvm_cem_complex(self.grid, g2_nl, self.patches, self.z2)
        U2_nl, _, _ = solve_all_electrodes_fvm3d(
            A2_nl, self.grid.n_act, L=16, omega=1.55, x0_mat=self.X2, rtol=1e-12
        )
        v2_ref = extract_all_protocols(self.U2, self.protos)
        v2_nl = extract_all_protocols(U2_nl, self.protos)
        dv2_exact = v2_nl["opp_unique_d8"] - v2_ref["opp_unique_d8"]

        _, dv2_slin = bm.predict_lin_adjoint(b_idx, g1_inc, g2_inc)
        _, dv2_mw = bm.predict_mw_born(b_idx, g1_inc, g2_inc)

        rel_slin = float(np.linalg.norm(dv2_slin["opp_unique_d8"] - dv2_exact) / np.linalg.norm(dv2_exact))
        rel_mw = float(np.linalg.norm(dv2_mw["opp_unique_d8"] - dv2_exact) / np.linalg.norm(dv2_exact))
        cos_mw = float(
            np.real(np.vdot(dv2_mw["opp_unique_d8"], dv2_exact))
            / (np.linalg.norm(dv2_mw["opp_unique_d8"]) * np.linalg.norm(dv2_exact))
        )
        self.assertGreater(cos_mw, 0.98)
        self.assertLess(rel_mw, rel_slin)

        # Also check compute_fd_metrics wrapper on clean healthy reference
        v1_ref = extract_all_protocols(self.U1, self.protos)
        m_h = compute_fd_metrics(
            v1_ref["opp_unique_d8"], v2_ref["opp_unique_d8"],
            v1_ref["opp_unique_d8"], v2_ref["opp_unique_d8"],
        )
        self.assertLess(m_h["bg_res_c_pct"], 1e-12)


class TestRobustPperp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(42)
        cls.M = 96
        cls.L = 16
        cls.F_d1 = cls.rng.normal(size=(2 * cls.M, 3 * cls.L))
        cls.F_sl = cls.F_d1 + 0.15 * cls.rng.normal(size=(2 * cls.M, 3 * cls.L))
        cls.F_sh = cls.F_d1 + 0.15 * cls.rng.normal(size=(2 * cls.M, 3 * cls.L))
        cls.F_zf = 0.10 * cls.rng.normal(size=(2 * cls.M, 3 * cls.L))

    def test_projector_invariants_and_presets(self):
        for preset, kw in [
            ("ens_r32", dict(F_skull_low=self.F_sl, F_skull_high=self.F_sh)),
            ("ens_r48", dict(F_skull_low=self.F_sl, F_skull_high=self.F_sh)),
            ("d1_hard_r48", {}),
            ("ens_zfd_r48", dict(F_skull_low=self.F_sl, F_skull_high=self.F_sh, F_z_minus_drift=self.F_zf)),
        ]:
            proj = build_robust_pperp(self.F_d1, preset=preset, **kw)
            P = proj.as_matrix()
            # Symmetry
            self.assertLess(float(np.linalg.norm(P - P.T)), 1e-12, preset)
            # Idempotency
            self.assertLess(float(np.linalg.norm(P @ P - P)), 1e-12, preset)
            # Exact nulling of retained left singular subspace U_r
            self.assertLess(float(np.linalg.norm(proj.apply(proj.U.T))), 1e-12, preset)

        # ens_zfd_r48 must fail loudly without F_z_minus_drift
        with self.assertRaises(ValueError):
            build_robust_pperp(self.F_d1, preset="ens_zfd_r48", F_skull_low=self.F_sl, F_skull_high=self.F_sh)

        # Soft preset checks (symmetry & contraction)
        p_soft = build_robust_pperp(
            self.F_d1, preset="ens_soft_e995", F_skull_low=self.F_sl, F_skull_high=self.F_sh
        )
        Ps = p_soft.as_matrix()
        self.assertLess(float(np.linalg.norm(Ps - Ps.T)), 1e-12)
        self.assertGreater(p_soft.eff_rank, 0.0)

    def test_dynamic_fault_masking_and_rebuilt_pperp(self):
        m_opp8 = build_masked_channel_indices("opp_unique_d8", bad_electrodes=0, n_el=16)
        m_skip5 = build_masked_channel_indices("skip5_d6", bad_electrodes=0, n_el=16)
        self.assertEqual(int(m_opp8.sum()), 72)
        self.assertEqual(int(m_opp8.size), 96)
        self.assertEqual(int(m_skip5.sum()), 144)
        self.assertEqual(int(m_skip5.size), 192)

        ddv = self.rng.normal(size=self.M) + 1j * self.rng.normal(size=self.M)
        out_m, mk, proj_m = apply_masked_pperp(
            ddv,
            "opp_unique_d8",
            bad_electrodes=0,
            F_d1_full=self.F_d1,
            preset="ens_r32",
            F_skull_low_full=self.F_sl,
            F_skull_high_full=self.F_sh,
        )
        self.assertEqual(out_m.shape, (2 * 72,))
        row_mask = np.concatenate([mk, mk])
        proj_direct = build_robust_pperp(
            self.F_d1[row_mask],
            preset="ens_r32",
            F_skull_low=self.F_sl[row_mask],
            F_skull_high=self.F_sh[row_mask],
        )
        out_direct = proj_direct.apply(ddv[mk])
        self.assertLess(float(np.linalg.norm(out_m - out_direct)), 1e-12)
        self.assertEqual(proj_m.real_dim, 2 * 72)

    def test_compensate_zl_gated(self):
        v1_r = np.ones(self.M, dtype=np.complex128) + 0.1j
        v2_r = 2.0 * np.ones(self.M, dtype=np.complex128) + 0.2j
        J1 = self.rng.normal(size=(self.M, self.L)) + 1j * self.rng.normal(size=(self.M, self.L))
        J2 = self.rng.normal(size=(self.M, self.L)) + 1j * self.rng.normal(size=(self.M, self.L))
        z1_n, z2_n = 0.04 - 0.04j, 0.01 - 0.002j

        # Below threshold (2% < 5%): must NOT apply update
        dz_small = 0.02 * np.ones(self.L)
        r_off = compensate_zl_gated(
            v1_r, v2_r, v1_r, v2_r,
            z1_n * (1.0 + dz_small), z2_n * (1.0 + dz_small),
            z1_n, z2_n, J1, J2, delta_z_thresh=0.05,
        )
        self.assertFalse(r_off["applied"])
        self.assertLess(float(np.linalg.norm(r_off["ddv_fd_c"])), 1e-14)

        # Above threshold (20% >= 5%): must compensate exact linear fault to ~0
        dz_big = 0.20 * np.linspace(-1.0, 1.0, self.L)
        z1_t = z1_n * (1.0 + dz_big)
        z2_t = z2_n * (1.0 + dz_big)
        v1_obs = v1_r + J1 @ (z1_t - z1_n)
        v2_obs = v2_r + J2 @ (z2_t - z2_n)
        r_on = compensate_zl_gated(
            v1_obs, v2_obs, v1_r, v2_r, z1_t, z2_t, z1_n, z2_n, J1, J2, delta_z_thresh=0.05
        )
        self.assertTrue(r_on["applied"])
        self.assertLess(float(np.linalg.norm(r_on["ddv_fd_c"])), 1e-12)

    def test_huber_irls_downweights_outlier(self):
        rng = np.random.default_rng(7)
        Q, _ = np.linalg.qr(rng.normal(size=(120, 8)))
        c_true = rng.normal(size=8)
        y = Q @ c_true
        y_corrupt = y.copy()
        y_corrupt[10] += 50.0  # single-channel outlier spike

        _, c_l2, _ = huber_irls_fit(Q, y_corrupt, n_iter=1, k_huber=1e9)
        _, c_hub, w_hub = huber_irls_fit(Q, y_corrupt, n_iter=20, k_huber=1.345)
        err_l2 = float(np.linalg.norm(c_l2 - c_true))
        err_hub = float(np.linalg.norm(c_hub - c_true))
        self.assertLess(err_hub, err_l2 * 0.1)
        self.assertLess(float(w_hub[10]), 0.1)
        bad = detect_channel_outliers(w_hub, threshold=0.5)
        self.assertTrue(bool(bad[10]))

    def test_belt_angle_estimator_and_nuisance_builder(self):
        grid = _make_synthetic_box_8x8x8()
        th, zs, _ = make_g2a_coords(n_el=16, z_lower_mm=-4.0, z_upper_mm=4.0)
        patches, _ = build_smooth_electrodes(grid, th, zs, 4.0, 4.0, 1.0e-4)
        gam = admittivity(0.25, 10000.0, 100_000.0) * np.ones(grid.n_act, dtype=np.complex128)
        A = assemble_fvm_cem_complex(grid, gam, patches, 0.01 - 0.002j)
        U, X, _ = solve_all_electrodes_fvm3d(A, grid.n_act, L=16)
        J_th, J_ax, J_zl = build_adjoint_jacobians_all(grid, gam, X, th, zs, 0.01 - 0.002j, 1.0e-4)

        protos = build_protocols(("opp_unique_d8",), n_el=16)
        v_ref = extract_all_protocols(U, protos)["opp_unique_d8"]
        J_belt = np.sum(J_th, axis=0) * (np.pi / 180.0)
        j_b = extract_all_protocols(J_belt, protos)["opp_unique_d8"]
        v_obs = v_ref + 1.25 * j_b
        est = estimate_belt_angle_uref_ls(v_obs, v_ref, j_b)
        self.assertAlmostEqual(est, 1.25, places=10)

        # Verify build_nuisance_matrix_real dimensions on surviving channels
        J_t_c = np.column_stack([extract_all_protocols(J_th[l], protos)["opp_unique_d8"] for l in range(16)])
        J_a_c = np.column_stack([extract_all_protocols(J_ax[l], protos)["opp_unique_d8"] for l in range(16)])
        J_z_c = np.column_stack([extract_all_protocols(J_zl[l], protos)["opp_unique_d8"] for l in range(16)])
        mk = build_masked_channel_indices("opp_unique_d8", 0)
        F_m = build_nuisance_matrix_real(
            J_t_c, J_a_c, J_z_c, J_t_c, J_a_c, J_z_c, v_ref, v_ref, 0.01, 0.01, ch_mask=mk
        )
        self.assertEqual(F_m.shape, (2 * 72, 48))

    def test_additive_drift_rank1_and_ols_k8_variance(self):
        rng = np.random.default_rng(123)
        M = 96
        ph = np.linspace(0.0, 2.0 * np.pi, M, endpoint=False)
        u_dip = 0.85 + 0.35 * np.cos(ph) + 0.25 * np.sin(ph)
        u_dip = u_dip / np.sqrt(np.mean(u_dip ** 2))

        # Pure rank-1 drift (alpha = 4x) removed cleanly by rank1_detrend
        sig = np.zeros((200, M), dtype=np.complex128)
        coeff = 4.0 * (rng.normal(size=(200, 1)) + 1j * rng.normal(size=(200, 1)))
        drift = coeff * u_dip[None, :]
        det, u_hat = rank1_detrend(sig + drift)
        self.assertLess(float(np.linalg.norm(det)), 1e-11)
        self.assertGreater(abs(float(np.dot(u_hat, u_dip / np.linalg.norm(u_dip)))), 0.999999)

        # CM-remove leaves dipole residual while rank1_detrend zeroes it
        cm_res = cm_remove(drift)
        self.assertGreater(float(np.linalg.norm(cm_res)), 1.0)

        # OLS linear detrend at t=0 removes ramp bias and matches K=8 variance factor 3.333x (+5.23 dB)
        K = 8
        N = 4000
        t = np.linspace(0.0, 1.0, K)
        s0 = np.ones((N, 1, M), dtype=np.complex128) * 0.5
        ramp = 4.0 * t[None, :, None] * u_dip[None, None, :]
        noiseless_est = ols_linear_detrend_t0(s0 + ramp)
        self.assertLess(float(np.max(np.abs(noiseless_est - 0.5))), 1e-12)

        nw = rng.normal(size=(N, K, M))
        var_avg = float(np.var(np.mean(nw, axis=1)))
        var_ols = float(np.var(ols_linear_detrend_t0(nw)))
        ratio = var_ols / var_avg
        # Theoretical ratio for K=8 linear OLS t=0 intercept vs mean: 2*(2K-1)/(K+1) = 30/9 = 3.3333
        self.assertAlmostEqual(ratio, 30.0 / 9.0, delta=0.12)
        db_pen = 10.0 * np.log10(ratio)
        self.assertAlmostEqual(db_pen, 5.23, delta=0.16)

    def test_existing_src_zero_regression_imports(self):
        for mod_name in (
            "src.cem_2d",
            "src.protocols",
            "src.features",
            "src.tinygn",
            "src.train_eval",
            "src.real_val",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)


if __name__ == "__main__":
    unittest.main()
