"""Unit tests for the backward-compatible `rank1_detrend` blind-SVD guard in `src/robust_pperp.py`.

Run via:
    ./.venv_eit/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from src.robust_pperp import rank1_detrend


def _prepatch_rank1_svd(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact pre-patch blind batch SVD projection formula for parity checks."""
    arr = np.asarray(X)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    is_cplx = np.iscomplexobj(X2)
    M_svd = np.vstack([np.real(X2), np.imag(X2)]) if is_cplx else X2.astype(np.float64)
    _, _, vh = np.linalg.svd(M_svd, full_matrices=False)
    u = vh[0].astype(np.float64)
    u_unit = u / float(np.linalg.norm(u))
    out = X2 - (X2 @ u_unit)[:, None] * u_unit[None, :]
    return (out[0] if is_1d else out), u_unit


class TestRank1DetrendGuard(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.M = 96
        ph = np.linspace(0.0, 2.0 * np.pi, self.M, endpoint=False)
        u_drift = 0.85 + 0.35 * np.cos(ph) + 0.25 * np.sin(ph)
        self.u_drift = u_drift / np.linalg.norm(u_drift)

        u_lesion = np.cos(2.0 * ph - 0.4) - 0.5 * np.sin(3.0 * ph)
        u_lesion = u_lesion - np.dot(u_lesion, self.u_drift) * self.u_drift
        self.u_lesion = u_lesion / np.linalg.norm(u_lesion)

    def test_default_blind_svd_warns_and_preserves_exact_output(self):
        c_d = 2.0 * (self.rng.normal(size=(40, 1)) + 1j * self.rng.normal(size=(40, 1)))
        c_l = 0.5 * (self.rng.normal(size=(40, 1)) + 1j * self.rng.normal(size=(40, 1)))
        X = c_d * self.u_drift[None, :] + c_l * self.u_lesion[None, :]

        ref_det, ref_u = _prepatch_rank1_svd(X)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            det, u_hat = rank1_detrend(X)

        user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user_warns), 1)
        self.assertIn("u_axis/cal_frames", str(user_warns[0].message))
        np.testing.assert_allclose(det, ref_det, atol=1e-15, rtol=0.0)
        np.testing.assert_allclose(u_hat, ref_u, atol=1e-15, rtol=0.0)

    def test_allow_blind_batch_svd_false_raises_value_error(self):
        X = self.rng.normal(size=(10, self.M)) + 1j * self.rng.normal(size=(10, self.M))
        with self.assertRaises(ValueError):
            rank1_detrend(X, allow_blind_batch_svd=False)

    def test_blind_batch_svd_n1_raises_value_error(self):
        x = self.rng.normal(size=self.M) + 1j * self.rng.normal(size=self.M)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(ValueError):
                rank1_detrend(x)
        self.assertEqual(len([w for w in caught if issubclass(w.category, UserWarning)]), 0)

    def test_cal_frames_k8_no_warning_and_recovers_axis_under_dominant_lesions(self):
        # Lesions dominate the test batch (10x drift amplitude) so blind SVD would latch onto u_lesion.
        c_d_test = 0.2 * (self.rng.normal(size=(60, 1)) + 1j * self.rng.normal(size=(60, 1)))
        c_l_test = 2.0 * (self.rng.normal(size=(60, 1)) + 1j * self.rng.normal(size=(60, 1)))
        X_lesion = c_l_test * self.u_lesion[None, :]
        X_test = X_lesion + c_d_test * self.u_drift[None, :]

        # Disjoint K=8 drift-dominated null calibration burst.
        c_d_cal = 1.0 * (self.rng.normal(size=(8, 1)) + 1j * self.rng.normal(size=(8, 1)))
        noise_cal = 0.01 * (self.rng.normal(size=(8, self.M)) + 1j * self.rng.normal(size=(8, self.M)))
        cal_k8 = c_d_cal * self.u_drift[None, :] + noise_cal

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            det, u_hat = rank1_detrend(X_test, cal_frames=cal_k8, allow_blind_batch_svd=False)

        self.assertEqual(len(caught), 0)
        cos_drift = abs(float(np.dot(u_hat, self.u_drift)))
        self.assertGreater(cos_drift, 0.99)
        rel_lesion_err = float(np.linalg.norm(det - X_lesion) / np.linalg.norm(X_lesion))
        self.assertLess(rel_lesion_err, 0.05)

    def test_u_axis_no_warning_and_exact_drift_removal(self):
        c_d = 0.5 * (self.rng.normal(size=(30, 1)) + 1j * self.rng.normal(size=(30, 1)))
        c_l = 3.0 * (self.rng.normal(size=(30, 1)) + 1j * self.rng.normal(size=(30, 1)))
        X_lesion = c_l * self.u_lesion[None, :]
        X_test = X_lesion + c_d * self.u_drift[None, :]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            det, u_hat = rank1_detrend(X_test, u_axis=self.u_drift, allow_blind_batch_svd=False)

        self.assertEqual(len(caught), 0)
        self.assertGreater(abs(float(np.dot(u_hat, self.u_drift))), 0.999999999999)
        np.testing.assert_allclose(det, X_lesion, atol=1e-12, rtol=0.0)

    def test_docstring_mentions_trap_and_cal_frames(self):
        doc = rank1_detrend.__doc__ or ""
        self.assertIn("0.007-0.142", doc)
        self.assertIn("cal_frames", doc)
        self.assertIn("allow_blind_batch_svd", doc)


if __name__ == "__main__":
    unittest.main()
