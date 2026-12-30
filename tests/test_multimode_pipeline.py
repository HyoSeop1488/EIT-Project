"""Unit tests for Gate 0 dataset schema, anti-leakage splits, and unified multi-mode pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.circ_cnn_shared import SharedEquivCircCNN, make_ring_tensor
from src.dataset_schema import (
    Gate0Dataset,
    load_gate0_dataset,
    save_gate0_npz,
    split_disjoint_subjects,
    validate_gate0_dataset,
)
from src.features import compute_rho_perp_2d
from src.multimode_pipeline import (
    apply_pperp_real,
    build_std_to_rel_perm,
    compute_calibrated_fd_features,
    export_dl_tensors,
    fit_train_null_pperp,
    reorder_std_to_rel_if_needed,
    train_and_evaluate_mode,
)
from src.protocols import build_channel_perm_from_pairs, build_protocol_pairs


def _make_synthetic_gate0(mode: str = "extremity", n_subj: int = 5, n_per: int = 20, seed: int = 7) -> Gate0Dataset:
    rng = np.random.default_rng(seed)
    M = 96
    N = n_subj * n_per
    v_ref10 = 1.0 + 0.1j + 0.05 * (rng.normal(size=(n_subj, M)) + 1j * rng.normal(size=(n_subj, M)))
    v_ref100 = 1.2 + 0.08j + 0.05 * (rng.normal(size=(n_subj, M)) + 1j * rng.normal(size=(n_subj, M)))

    V10 = np.zeros((N, M), dtype=np.complex128)
    V100 = np.zeros((N, M), dtype=np.complex128)
    ybin = np.zeros(N, dtype=np.int64)
    sec8 = np.full(N, -1, dtype=np.int64)
    xyzr = np.zeros((N, 4), dtype=np.float64)
    mask = np.zeros((N, 16, 16), dtype=np.uint8)
    shift = np.zeros((N, 3), dtype=np.float64)
    sids = np.repeat(np.arange(n_subj, dtype=np.int64), n_per)

    # Sector-specific complex signature so TinyML learns cleanly in tiny unit test
    for i in range(N):
        sid = int(sids[i])
        is_pos = (i % n_per) < int(0.6 * n_per)
        n1 = 1e-4 * (rng.normal(size=M) + 1j * rng.normal(size=M))
        n2 = 1e-4 * (rng.normal(size=M) + 1j * rng.normal(size=M))
        V10[i] = v_ref10[sid] + n1
        V100[i] = v_ref100[sid] + n2
        if is_pos:
            s = int(i % 8)
            ybin[i] = 1
            sec8[i] = s
            ang = np.deg2rad(s * 45.0 + 22.5)
            xyzr[i] = [30.0 * np.cos(ang), 30.0 * np.sin(ang), 0.0, 12.0]
            mask[i, 6:10, 6:10] = 1
            # Add localized sector pulse in 100 kHz channel slice
            ch0 = (s * 12) % M
            V100[i, ch0 : ch0 + 6] += 0.02 + 0.015j
        shift[i] = [0.1, 0.2, 1.01]

    return Gate0Dataset(
        V_10k=V10,
        V_100k=V100,
        V_ref_10k=v_ref10,
        V_ref_100k=v_ref100,
        label_bin=ybin,
        sector8=sec8,
        lesion_xyz_r=xyzr,
        mask_3d=mask,
        anatomy_slice=np.ones((16, 16), dtype=np.uint8),
        meta_shift=shift,
        subject_id=sids,
        mode=mode,
        protocol="opp_unique_d8",
        extent_mm=np.array([-60.0, 60.0, -60.0, 60.0]),
        provenance="UNIT_TEST_SYNTHETIC",
    )


class TestMultiModePipeline(unittest.TestCase):
    def test_gate0_save_load_roundtrip_and_validation(self) -> None:
        ds = _make_synthetic_gate0("cranial")
        validate_gate0_dataset(ds)
        with tempfile.TemporaryDirectory() as td:
            p = save_gate0_npz(Path(td) / "test_gate0.npz", ds)
            loaded = load_gate0_dataset(p)
            self.assertEqual(loaded.mode, "cranial")
            self.assertEqual(loaded.n_samples, ds.n_samples)
            self.assertEqual(loaded.mask_3d.shape, ds.mask_3d.shape)
            np.testing.assert_allclose(loaded.V_100k, ds.V_100k, atol=1e-12)

    def test_disjoint_subject_split_blocks_leakage(self) -> None:
        sids = np.array([0, 0, 1, 1, 2, 3, 4], dtype=np.int64)
        splits = split_disjoint_subjects(sids, train_subjects=(0, 1, 2), val_subjects=(3,), test_subjects=(4,))
        self.assertFalse(np.any(splits["train"] & splits["val"]))
        self.assertFalse(np.any(splits["train"] & splits["test"]))
        self.assertFalse(np.any(splits["val"] & splits["test"]))
        with self.assertRaises(ValueError):
            split_disjoint_subjects(sids, train_subjects=(0, 1), val_subjects=(1, 2), test_subjects=(3,))

    def test_train_evaluate_and_dl_export_hook(self) -> None:
        ds = _make_synthetic_gate0("extremity", n_subj=5, n_per=20, seed=11)
        art = train_and_evaluate_mode(ds, epochs=8, pperp_max_rank=4, seed=11)
        self.assertEqual(art.mode, "extremity")
        self.assertGreaterEqual(art.metrics["test_auroc_int8_sim"], 0.85)
        self.assertEqual(art.metrics["w_2cls_used"], 0.0)
        self.assertIsNone(art.metrics["test_bal2_int8_sim"])
        self.assertEqual(art.metrics["bytes_scope"], "ESTIMATED_INT8_BYTES")
        self.assertEqual(art.metrics["eval_scope"], "SIMULATED_INT8_EVAL")

        dl = export_dl_tensors(ds, art.U_nuis, ds.subject_id == 4)
        self.assertEqual(dl["X_ring"].shape[0], 20)
        self.assertEqual(dl["mask_3d"].shape, (20, 16, 16))

    def test_std_to_rel_perm_and_commutes_with_pperp(self) -> None:
        rng = np.random.default_rng(123)
        for proto in ("opp_unique_d8", "skip5_d6"):
            pairs_std = build_protocol_pairs(proto, n_el=16, rel_order=False)
            pairs_rel = build_protocol_pairs(proto, n_el=16, rel_order=True)
            perm = build_std_to_rel_perm(proto, n_el=16)
            self.assertTrue(np.array_equal(pairs_std[perm], pairs_rel))

            M = len(pairs_std)
            X_c = rng.normal(size=(12, M)) + 1j * rng.normal(size=(12, M))
            X_r = np.concatenate([X_c.real, X_c.imag], axis=1)

            X_c_rel = reorder_std_to_rel_if_needed(X_c, protocol=proto, sensor_type="ring_g2a")
            X_r_rel = reorder_std_to_rel_if_needed(X_r, protocol=proto, sensor_type="ring_g2a")
            np.testing.assert_allclose(X_r_rel[:, :M], X_c_rel.real, atol=0.0)
            np.testing.assert_allclose(X_r_rel[:, M:], X_c_rel.imag, atol=0.0)

            # Double-reorder guard & planar_4x4 exclusion
            np.testing.assert_array_equal(
                reorder_std_to_rel_if_needed(
                    X_r_rel, protocol=proto, sensor_type="ring_g2a", input_rel_order=True
                ),
                X_r_rel,
            )
            np.testing.assert_array_equal(
                reorder_std_to_rel_if_needed(X_r, protocol=proto, sensor_type="planar_4x4"),
                X_r,
            )

            # Orthogonal permutation commutes with train-null P_perp
            y_bin = np.array([0] * 8 + [1] * 4, dtype=np.int64)
            U_std = fit_train_null_pperp(X_r, y_bin, max_rank=4, energy_keep=0.90)
            U_rel = fit_train_null_pperp(X_r_rel, y_bin, max_rank=4, energy_keep=0.90)
            self.assertEqual(U_std.shape, U_rel.shape)
            proj_then_perm = reorder_std_to_rel_if_needed(
                apply_pperp_real(X_r, U_std), protocol=proto, sensor_type="ring_g2a"
            )
            perm_then_proj = apply_pperp_real(X_r_rel, U_rel)
            np.testing.assert_allclose(proj_then_perm, perm_then_proj, atol=1e-12)

            with self.assertRaises(ValueError):
                reorder_std_to_rel_if_needed(X_r[:, :-1], protocol=proto, sensor_type="ring_g2a")
            with self.assertRaises(ValueError):
                reorder_std_to_rel_if_needed(
                    X_r, protocol=proto, sensor_type="ring_g2a", input_rel_order=1  # type: ignore[arg-type]
                )

    def test_rel_order_restores_cyclic_shift_equivariance_on_circcnn(self) -> None:
        rng = np.random.default_rng(77)
        for proto in ("opp_unique_d8", "skip5_d6"):
            pairs_std = build_protocol_pairs(proto, n_el=16, rel_order=False)
            M = len(pairs_std)
            # Rotate electrodes by +1 (22.5 deg) and +2 (45 deg = 1 sector of s8)
            pi1, sv1 = build_channel_perm_from_pairs(pairs_std, lambda e: (e - 1) % 16)
            pi2, sv2 = build_channel_perm_from_pairs(pairs_std, lambda e: (e - 2) % 16)
            v0 = rng.normal(size=(1, M)) + 1j * rng.normal(size=(1, M))
            v1 = v0[:, pi1] * sv1[None, :]
            v2 = v0[:, pi2] * sv2[None, :]
            X0 = np.concatenate([v0.real, v0.imag], axis=1)
            X1 = np.concatenate([v1.real, v1.imag], axis=1)
            X2 = np.concatenate([v2.real, v2.imag], axis=1)

            X0_rel = reorder_std_to_rel_if_needed(X0, protocol=proto, sensor_type="ring_g2a")
            X1_rel = reorder_std_to_rel_if_needed(X1, protocol=proto, sensor_type="ring_g2a")
            X2_rel = reorder_std_to_rel_if_needed(X2, protocol=proto, sensor_type="ring_g2a")
            R0_rel = make_ring_tensor(X0_rel, protocol=proto, normalize_l2=False)
            R1_rel = make_ring_tensor(X1_rel, protocol=proto, normalize_l2=False)
            R2_rel = make_ring_tensor(X2_rel, protocol=proto, normalize_l2=False)
            R0_std = make_ring_tensor(X0, protocol=proto, normalize_l2=False)
            R2_std = make_ring_tensor(X2, protocol=proto, normalize_l2=False)

            model = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, seed=5)
            o0_rel, _ = model.forward_cache(R0_rel)
            o1_rel, _ = model.forward_cache(R1_rel)
            o2_rel, _ = model.forward_cache(R2_rel)
            o0_std, _ = model.forward_cache(R0_std)
            o2_std, _ = model.forward_cache(R2_std)

            # Without std->rel_order, equivariance is broken
            self.assertGreater(
                float(np.max(np.abs(o2_std["s8"] - np.roll(o0_std["s8"], 1, axis=1)))), 1e-2
            )

            # With std->rel_order, exact cyclic-shift equivariance holds to <= 1e-12
            self.assertLessEqual(float(np.max(np.abs(o0_rel["bin"] - o1_rel["bin"]))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(o0_rel["2cls"] - o1_rel["2cls"]))), 1e-12)
            self.assertLessEqual(
                float(np.max(np.abs(o2_rel["s8"] - np.roll(o0_rel["s8"], 1, axis=1)))), 1e-12
            )
            ang = 2.0 * np.pi / 16.0
            rot_xy = np.array(
                [
                    o0_rel["xy"][0, 0] * np.cos(ang) - o0_rel["xy"][0, 1] * np.sin(ang),
                    o0_rel["xy"][0, 0] * np.sin(ang) + o0_rel["xy"][0, 1] * np.cos(ang),
                ]
            )
            self.assertLessEqual(float(np.max(np.abs(o1_rel["xy"][0] - rot_xy))), 1e-12)

    def test_train_evaluate_wires_imbalanced_2cls_with_prob_threshold(self) -> None:
        ds = _make_synthetic_gate0("cranial", n_subj=5, n_per=32, seed=19)
        y2 = np.full(ds.n_samples, -1, dtype=np.int64)
        pos_idx = np.where(ds.label_bin == 1)[0]
        # Imbalanced 1:3 resistive(0) vs conductive(1) with clear real/imag sign contrast
        for k, idx in enumerate(pos_idx):
            cls_val = 0 if (k % 4 == 0) else 1
            y2[idx] = cls_val
            ch0 = (int(ds.sector8[idx]) * 12) % ds.n_channels
            ds.V_100k[idx, ch0 : ch0 + 6] = ds.V_ref_100k[ds.subject_id[idx], ch0 : ch0 + 6] + (
                (-0.02 - 0.015j) if cls_val == 0 else (0.02 + 0.015j)
            )
        ds.label_2cls = y2

        art = train_and_evaluate_mode(ds, epochs=25, pperp_max_rank=4, w_2cls=0.6, seed=19)
        self.assertEqual(art.metrics["w_2cls_used"], 0.6)
        self.assertIsNotNone(art.metrics["test_bal2_int8_sim"])
        self.assertGreaterEqual(float(art.metrics["test_bal2_int8_sim"]), 0.75)

        # Confirm >= 0.5 probability thresholding predicts both classes (not collapsed to 1)
        te_pos = ds.label_bin[art.test_indices] == 1
        preds_2 = (art.test_preds_int8["2cls"][te_pos] >= 0.5).astype(np.int64)
        self.assertIn(0, preds_2)
        self.assertIn(1, preds_2)

    def test_compute_rho_perp_2d_and_ci_clip_invariants(self) -> None:
        rng = np.random.default_rng(202)
        M = 96
        r1 = rng.normal(size=(3, M)) + 1j * rng.normal(size=(3, M))
        r2 = rng.normal(size=(3, M)) + 1j * rng.normal(size=(3, M))
        # Inject one extreme zero-crossing channel |c_i| >> 1.2
        r1[:, 5] = 0.05 * r1[:, 5]
        v1 = r1 + 0.03 * (rng.normal(size=(3, M)) + 1j * rng.normal(size=(3, M)))
        v2 = r2 + 0.03 * (rng.normal(size=(3, M)) + 1j * rng.normal(size=(3, M)))

        rho0 = compute_rho_perp_2d(v1, v2, r1, r2, clip_abs=1.2, rho_clip=5.0)
        self.assertEqual(rho0.shape, (3, 2))
        self.assertTrue(np.all(np.isfinite(rho0)))

        # Channel permutation invariance
        perm = rng.permutation(M)
        rho_p = compute_rho_perp_2d(v1[:, perm], v2[:, perm], r1[:, perm], r2[:, perm], clip_abs=1.2, rho_clip=5.0)
        np.testing.assert_allclose(rho_p, rho0, atol=1e-12)

        # Global complex common-mode scaling invariance on (v1, v2)
        alpha_cm = 1.8 * np.exp(1j * 0.4)
        rho_s = compute_rho_perp_2d(alpha_cm * v1, alpha_cm * v2, r1, r2, clip_abs=1.2, rho_clip=5.0)
        np.testing.assert_allclose(rho_s, rho0, atol=1e-12)

        # 1D frame parity vs 2D batch
        rho_1d = compute_rho_perp_2d(v1[0], v2[0], r1[0], r2[0], clip_abs=1.2, rho_clip=5.0)
        np.testing.assert_allclose(rho_1d, rho0[0], atol=1e-13)

        # Validation errors
        with self.assertRaises(ValueError):
            compute_rho_perp_2d(v1, v2, r1, r2, clip_abs=0.0)
        with self.assertRaises(ValueError):
            compute_rho_perp_2d(v1, v2, r1, r2, rho_clip=-1.0)

        # ci_clip_abs matches None when max|c_i| <= clip_abs
        ds_small = _make_synthetic_gate0("extremity", n_subj=2, n_per=6, seed=31)
        x_base = compute_calibrated_fd_features(ds_small, ci_clip_abs=None)
        x_huge = compute_calibrated_fd_features(ds_small, ci_clip_abs=100.0)
        np.testing.assert_allclose(x_base, x_huge, atol=1e-15)

        # End-to-end opt-in B1_w15 path in train_and_evaluate_mode
        ds = _make_synthetic_gate0("extremity", n_subj=5, n_per=24, seed=29)
        y2 = np.full(ds.n_samples, -1, dtype=np.int64)
        pos_idx = np.where(ds.label_bin == 1)[0]
        for k, idx in enumerate(pos_idx):
            cls_val = k % 2
            y2[idx] = cls_val
            ds.V_100k[idx] += (0.02 + 0.01j) if cls_val == 1 else (-0.02 + 0.01j)
        ds.label_2cls = y2
        art = train_and_evaluate_mode(
            ds, epochs=10, pperp_max_rank=4, w_2cls=1.5, ci_clip_abs=1.2, use_rho_perp=True, seed=29
        )
        self.assertEqual(art.metrics["feature_contract"], "DUAL_FD_PLUS_ALPHA_V2_RES")
        self.assertEqual(art.metrics["int8_bytes_est"], 1700)
        self.assertEqual(art.metrics["extra_scaler_bytes_fp32"], 16)
        self.assertEqual(art.metrics["macs_est"], 14944)
        self.assertTrue(art.metrics["use_rho_perp"])


if __name__ == "__main__":
    unittest.main()
