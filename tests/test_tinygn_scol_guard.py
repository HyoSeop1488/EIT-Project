"""Fast local CPU unit tests for `s_col_ref` / `s_col_floor_frac` guards in `src/tinygn.py`.

Uses stdlib `unittest` (zero extra dependencies, zero downloads). Run via:
    ./.venv_eit/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import unittest

import numpy as np

from src.cem_2d import CEMForward, build_disk_mesh, extract_voltages
from src.protocols import build_protocol_pairs
from src.robust_pperp import build_masked_channel_indices
from src.tinygn import build_gn_projector, build_weighted_tikh_svd, projector_from_svd

# Captured verbatim before patching `src/tinygn.py` (seed=42, (96, 200) normal with col 17 = 0).
_PREPATCH_REF = {
    0.00: (2.0034402787522606e02, "e4d8a08d6fb2ee48", "ad036a5cdae18b8f"),
    0.25: (6.3730604688432216e01, "c65d3402dc9a3072", "67f0746c8e9e2ab7"),
    0.50: (2.0308009399671562e01, "9778b026de6fe57a", "52f5755507802ce5"),
    1.00: (2.0729166666666665e00, "bbd2e9825797ca31", "8bde877ecb812d3b"),
}


class TestTinyGNScolGuard(unittest.TestCase):
    def test_default_backward_compatibility_exact(self):
        rng = np.random.default_rng(42)
        J = rng.normal(size=(96, 200))
        J[:, 17] = 0.0

        for p, (tr_ref, sc_sha_ref, R_sha_ref) in _PREPATCH_REF.items():
            # Pre-patch formula computed directly in-test
            s_ref = np.linalg.norm(J, axis=0)
            scale_ref = np.where(s_ref > 0.0, s_ref, 1.0) ** (-float(p))
            U_r, sv_r, Vt_r = np.linalg.svd(J * scale_ref[None, :], full_matrices=False)
            tr_r = float(np.sum(sv_r**2) / J.shape[0])

            U, sv, Vt, sc, tr = build_weighted_tikh_svd(J, p=p)
            R = build_gn_projector(J, lam_rel=10.0, p=p)

            self.assertEqual(tr, tr_ref)
            self.assertEqual(hashlib.sha256(sc.tobytes()).hexdigest()[:16], sc_sha_ref)
            self.assertEqual(hashlib.sha256(np.ascontiguousarray(R).tobytes()).hexdigest()[:16], R_sha_ref)
            np.testing.assert_allclose(U, U_r, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(sv, sv_r, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(Vt, Vt_r, rtol=0.0, atol=1e-15)
            np.testing.assert_allclose(sc, scale_ref, rtol=0.0, atol=1e-15)
            self.assertEqual(tr, tr_r)
            self.assertEqual(sc[17], 1.0)

            # Explicit default arguments and matching unmasked `s_col_ref` are bit-identical
            U2, sv2, Vt2, sc2, tr2 = build_weighted_tikh_svd(J, p=p, s_col_ref=None, s_col_floor_frac=0.0)
            U3, sv3, Vt3, sc3, tr3 = build_weighted_tikh_svd(J, p=p, s_col_ref=s_ref, s_col_floor_frac=0.0)
            for a, b in ((U, U2), (sv, sv2), (Vt, Vt2), (sc, sc2), (U, U3), (sv, sv3), (Vt, Vt3), (sc, sc3)):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(tr, tr2)
            self.assertEqual(tr, tr3)

    def test_input_validation_raises_value_error(self):
        rng = np.random.default_rng(7)
        J = rng.normal(size=(24, 16))
        s_ok = np.linalg.norm(J, axis=0)

        bad_refs = [
            s_ok[:-1],
            s_ok.reshape(1, -1),
            np.array(1.0),
            np.where(np.arange(16) == 3, -1e-6, s_ok),
            np.where(np.arange(16) == 5, np.nan, s_ok),
            np.where(np.arange(16) == 6, np.inf, s_ok),
            np.where(np.arange(16) == 7, -np.inf, s_ok),
            s_ok.astype(np.complex128),
            np.ones(16, dtype=bool),
        ]
        for bad in bad_refs:
            with self.assertRaises(ValueError):
                build_weighted_tikh_svd(J, p=0.0, s_col_ref=bad)
            with self.assertRaises(ValueError):
                build_gn_projector(J, lam_rel=1.0, p=0.5, s_col_ref=bad)

        for bad_floor in (-0.01, -1.0, np.nan, np.inf, -np.inf, True, False, "0.25"):
            with self.assertRaises(ValueError):
                build_weighted_tikh_svd(J, p=0.0, s_col_floor_frac=bad_floor)
            with self.assertRaises(ValueError):
                build_gn_projector(J, lam_rel=1.0, p=0.5, s_col_floor_frac=bad_floor)

    def test_zero_column_and_all_zero_median_edge_cases(self):
        rng = np.random.default_rng(11)
        J = rng.normal(size=(20, 12))
        s_ref = np.linalg.norm(J, axis=0)
        s_ref[4] = 0.0

        # With floor_frac > 0, zero column in s_col_ref is lifted to floor_frac * median(s_ref)
        floor_frac = 0.25
        expected_floor = floor_frac * float(np.median(s_ref))
        U, sv, Vt, sc, tr = build_weighted_tikh_svd(J, p=0.5, s_col_ref=s_ref, s_col_floor_frac=floor_frac)
        self.assertGreater(expected_floor, 0.0)
        self.assertAlmostEqual(float(sc[4]), expected_floor ** (-0.5), places=14)
        self.assertTrue(np.all(np.isfinite(sc)))
        R_wrap = build_gn_projector(J, lam_rel=2.0, p=0.5, s_col_ref=s_ref, s_col_floor_frac=floor_frac)
        R_exp = projector_from_svd(U, sv, Vt, sc, tr, lam_rel=2.0)
        np.testing.assert_array_equal(R_wrap, R_exp)

        # All-zero Jacobian: median == 0, s_safe falls back to 1.0 with no NaN/Inf
        J_zero = np.zeros((16, 10), dtype=np.float64)
        _, svz, _, scz, trz = build_weighted_tikh_svd(J_zero, p=0.5, s_col_floor_frac=0.25)
        self.assertTrue(np.all(np.isfinite(scz)))
        np.testing.assert_array_equal(scz, np.ones(10, dtype=np.float64))
        self.assertEqual(trz, 0.0)
        self.assertTrue(np.all(svz == 0.0))

    def test_synthetic_blind_spot_reproduction_and_suppression(self):
        radius = 0.10
        mesh = build_disk_mesh(radius=radius, n_rings=10, n_per_period=8, edges_per_el=2, n_el=16)
        fwd = CEMForward(mesh, h_z=1.0)
        sig_bg = np.full(mesh.n_tri, 0.25, dtype=np.float64)
        phi_b, U_b, _ = fwd.solve_basis(sig_bg, z_el=1e-4)
        pairs = build_protocol_pairs("adj_d1", n_el=16, rel_order=False)
        v_ref = extract_voltages(U_b, pairs)
        J_full = fwd.compute_jacobian(phi_b, pairs)

        mask_e0 = build_masked_channel_indices("adj_d1", [0], n_el=16, rel_order=False)
        self.assertEqual(int(mask_e0.sum()), 156)
        self.assertEqual(int(mask_e0.size), 208)
        J_mask = J_full[mask_e0, :]

        s_full = np.linalg.norm(J_full, axis=0)
        s_mask = np.linalg.norm(J_mask, axis=0)
        s_ratio = s_mask / np.maximum(s_full, 1e-30)
        worst_idx = int(np.argmin(s_ratio))
        drop_factor = float(1.0 / s_ratio[worst_idx])
        self.assertGreater(drop_factor, 10.0)

        # Clean synthetic opposite-side inclusion near (-0.55*R, 0.0), opposite e0 at (+R, 0.0)
        inc_center = np.array([-0.55 * radius, 0.0])
        inc_mask = np.sum((mesh.tri_centroid - inc_center[None, :]) ** 2, axis=1) <= (0.15 * radius) ** 2
        self.assertGreater(int(inc_mask.sum()), 0)
        sig_inc = sig_bg.copy()
        sig_inc[inc_mask] = 0.50
        _, U_inc, _ = fwd.solve_basis(sig_inc, z_el=1e-4)
        dv_inc = extract_voltages(U_inc, pairs) - v_ref

        lam_rel = 1.0e-3
        R_full = build_gn_projector(J_full, lam_rel=lam_rel, p=0.50)
        R_unfl = build_gn_projector(J_mask, lam_rel=lam_rel, p=0.50)
        R_froz = build_gn_projector(J_mask, lam_rel=lam_rel, p=0.50, s_col_ref=s_full)
        R_fl25 = build_gn_projector(J_mask, lam_rel=lam_rel, p=0.50, s_col_floor_frac=0.25)

        def _gain(R_m: np.ndarray) -> float:
            return float(np.linalg.norm(R_m[worst_idx]) / max(np.linalg.norm(R_full[worst_idx]), 1e-30))

        g_unfl = _gain(R_unfl)
        g_froz = _gain(R_froz)
        g_fl25 = _gain(R_fl25)

        # Print exact gains for audit transparency
        print(
            f"\n[blind-spot lam_rel={lam_rel:.0e}, drop={drop_factor:.2f}x at tri #{worst_idx}] "
            f"unmasked=1.000x | masked_unfloored={g_unfl:.4f}x | "
            f"masked_s_col_ref={g_froz:.4f}x | masked_floor_0.25={g_fl25:.4f}x"
        )

        # Verify reproduction & suppression at sharp lam_rel
        self.assertGreater(g_unfl, 1.5)
        self.assertLess(g_froz, 1.0)
        self.assertLess(g_fl25, g_unfl)

        # Verify frozen s_col_ref preserves opposite-side inclusion peak localization
        ds_froz = R_froz @ dv_inc[mask_e0]
        peak_xy = mesh.tri_centroid[int(np.argmax(ds_froz))]
        pe_frac = float(np.linalg.norm(peak_xy - inc_center) / radius)
        self.assertLess(pe_frac, 0.25)


if __name__ == "__main__":
    unittest.main()
