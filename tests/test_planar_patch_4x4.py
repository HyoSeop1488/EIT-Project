"""Unit tests for planar 4x4 surface-projected CEM electrodes & Gate 0 schema extensions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.circ_cnn_shared import SharedEquivCircCNN, audit_zero_and_white_noise_fpr
from src.dataset_schema import Gate0Dataset, load_gate0_dataset, save_gate0_npz
from src.fvm3d_cem import (
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_planar_patch_4x4_electrodes,
    collect_all_exposed_faces,
    solve_all_electrodes_fvm3d,
)
from src.planar_tinyml import (
    TinyPlanarMLP,
    audit_planar_zero_and_white_noise_fpr,
    evaluate_planar_calibrated,
)


def _make_slab_grid() -> tuple:
    xs = np.linspace(-40.0, 40.0, 11)
    ys = np.linspace(-30.0, 30.0, 9)
    zs = np.linspace(-40.0, 40.0, 11)
    vol = np.ones((len(xs), len(ys), len(zs)), dtype=np.uint8)
    grid = build_fvm_grid(vol, xs, ys, zs, iz_belt=5, center_xy=(0.0, 0.0))
    return grid


class TestPlanarPatch4x4(unittest.TestCase):
    def test_planar_patch_plus_y_symmetry_and_reciprocity(self) -> None:
        grid = _make_slab_grid()
        patches, info = build_planar_patch_4x4_electrodes(
            grid, normal_axis="+y", pitch_mm=14.0, sigma_mm=5.0
        )
        self.assertEqual(len(patches), 16)
        self.assertEqual(info["kernel"], "planar_4x4_surface_projected_robin")
        el_xyz = np.asarray(info["centers_xyz_mm"])
        self.assertEqual(el_xyz.shape, (16, 3))
        # All electrodes must sit on the +y outer side
        self.assertTrue(np.all(el_xyz[:, 1] > 15.0))

        gamma = np.full(grid.n_act, admittivity(0.35, 8000.0, 100_000.0), dtype=np.complex128)
        z_l = np.full(16, 0.003 * (1.0 - 0.15j), dtype=np.complex128)
        A = assemble_fvm_cem_complex(grid, gamma, patches, z_l, check_sym=True)
        U, _, stats = solve_all_electrodes_fvm3d(A, grid.n_act, L=16, rtol=1e-9, maxiter=1000)
        self.assertEqual(U.shape, (16, 16))
        self.assertLess(float(stats["recip_err"]), 1e-8)

    def test_planar_patch_plus_z_cap_and_shift_rot(self) -> None:
        grid = _make_slab_grid()
        surf = collect_all_exposed_faces(grid)
        _, info0 = build_planar_patch_4x4_electrodes(
            grid, normal_axis="+z", pitch_mm=14.0, sigma_mm=5.0, surf_xyz_override=surf
        )
        _, info1 = build_planar_patch_4x4_electrodes(
            grid,
            normal_axis="+z",
            pitch_mm=14.0,
            shift_uv_mm=(4.0, -3.0),
            rot_deg=15.0,
            sigma_mm=5.0,
            surf_xyz_override=surf,
        )
        c0 = np.asarray(info0["centers_xyz_mm"])
        c1 = np.asarray(info1["centers_xyz_mm"])
        self.assertTrue(np.all(c0[:, 2] > 25.0))
        self.assertGreater(float(np.linalg.norm(c1.mean(axis=0) - c0.mean(axis=0))), 1.0)

    def test_schema_optional_dual_interface_fields_roundtrip(self) -> None:
        M, N = 96, 10
        el_xyz = np.zeros((16, 3), dtype=np.float64)
        ds = Gate0Dataset(
            V_10k=np.ones((N, M), dtype=np.complex128),
            V_100k=np.ones((N, M), dtype=np.complex128),
            V_ref_10k=np.ones((2, M), dtype=np.complex128),
            V_ref_100k=np.ones((2, M), dtype=np.complex128),
            label_bin=np.array([0, 1] * 5, dtype=np.int64),
            sector8=np.array([-1, 2] * 5, dtype=np.int64),
            lesion_xyz_r=np.zeros((N, 4), dtype=np.float64),
            mask_3d=np.zeros((N, 8, 8), dtype=np.uint8),
            anatomy_slice=np.ones((8, 8), dtype=np.uint8),
            meta_shift=np.zeros((N, 3), dtype=np.float64),
            subject_id=np.repeat([0, 1], 5).astype(np.int64),
            mode="breast",
            protocol="opp_unique_d8",
            sensor_type="planar_4x4",
            el_xyz_mm=el_xyz,
            label_2cls=np.array([-1, 1] * 5, dtype=np.int64),
            pathology_id=np.array([0, 3] * 5, dtype=np.int64),
            sub_anatomy="idc_native",
        )
        with tempfile.TemporaryDirectory() as td:
            p = save_gate0_npz(Path(td) / "planar.npz", ds)
            loaded = load_gate0_dataset(p)
            self.assertEqual(loaded.sensor_type, "planar_4x4")
            self.assertEqual(loaded.sub_anatomy, "idc_native")
            self.assertEqual(loaded.el_xyz_mm.shape, (16, 3))
            np.testing.assert_array_equal(loaded.label_2cls, ds.label_2cls)
            np.testing.assert_array_equal(loaded.pathology_id, ds.pathology_id)

    def test_tiny_planar_mlp_return_probs_and_early_stop(self) -> None:
        rng = np.random.default_rng(13)
        d_in = 16
        X_tr = rng.normal(0.0, 0.2, size=(60, d_in))
        y_bin_tr = np.array([0] * 24 + [1] * 36, dtype=np.int64)
        X_tr[y_bin_tr == 1, :4] += 1.0
        y_2cls_tr = np.where(y_bin_tr == 1, np.arange(60) % 2, -1)
        y_q4_tr = np.where(y_bin_tr == 1, np.arange(60) % 4, -1)
        y_uvd_tr = np.zeros((60, 3), dtype=np.float64)

        X_va = rng.normal(0.0, 0.2, size=(20, d_in))
        y_bin_va = np.array([0] * 10 + [1] * 10, dtype=np.int64)
        X_va[y_bin_va == 1, :4] += 1.0

        mlp = TinyPlanarMLP(d_in=d_in, h1=8, h2=6, seed=13)
        info_vl = mlp.fit(
            X_tr, y_bin_tr, y_2cls_tr, y_q4_tr, y_uvd_tr, X_va, y_bin_va,
            epochs=20, early_stop_metric="val_loss", seed=13,
        )
        self.assertEqual(info_vl["early_stop_metric"], "val_loss")
        self.assertTrue(np.isfinite(info_vl["best_val_loss"]))
        self.assertGreaterEqual(info_vl["best_epoch"], 1)

        info_au = mlp.fit(
            X_tr, y_bin_tr, y_2cls_tr, y_q4_tr, y_uvd_tr, X_va, y_bin_va,
            epochs=20, early_stop_metric="val_auroc", seed=13,
        )
        self.assertEqual(info_au["early_stop_metric"], "val_auroc")
        self.assertGreaterEqual(info_au["best_val_auroc"], 0.90)

        with self.assertRaises(ValueError):
            mlp.fit(
                X_tr, y_bin_tr, y_2cls_tr, y_q4_tr, y_uvd_tr, X_va, y_bin_va,
                epochs=5, early_stop_metric="unknown_metric",
            )

        # Default returns raw logits; return_probs=True returns exact sigmoid in [0, 1]
        mlp.b3[0] = 4.0
        out_logit = mlp.forward(X_va, return_probs=False)
        out_prob = mlp.forward(X_va, return_probs=True)
        out_i8_prob = mlp.forward_int8_sim(X_va, return_probs=True)
        self.assertTrue(np.any(out_logit["bin"] > 1.0))
        self.assertTrue(np.all((out_prob["bin"] >= 0.0) & (out_prob["bin"] <= 1.0)))
        self.assertTrue(np.all((out_i8_prob["bin"] >= 0.0) & (out_i8_prob["bin"] <= 1.0)))
        np.testing.assert_allclose(
            out_prob["bin"], 1.0 / (1.0 + np.exp(-np.clip(out_logit["bin"], -30.0, 30.0))), atol=1e-12
        )

    def test_audit_planar_zero_and_white_noise_fpr(self) -> None:
        d_in = 12
        mlp = TinyPlanarMLP(d_in=d_in, h1=8, h2=6, seed=5)
        mlp.b3[0] = 3.0  # Strong positive bias -> flagged=True

        res_pos = audit_planar_zero_and_white_noise_fpr(
            mlp, thresholds={"cal_th": 0.5}, noise_std=0.05, n_samples=50, seed=42
        )
        res_pos2 = audit_planar_zero_and_white_noise_fpr(
            mlp, thresholds={"cal_th": 0.5}, noise_std=0.05, n_samples=50, seed=42
        )
        self.assertEqual(res_pos, res_pos2)
        self.assertTrue(res_pos["flagged"])
        expected_zero = float(mlp.forward(np.zeros((1, d_in)))["bin"][0])
        self.assertAlmostEqual(res_pos["logit_zero"], expected_zero, places=12)

        # Schema matches SharedEquivCircCNN audit_zero_and_white_noise_fpr verbatim
        ring_model = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, seed=5)
        res_ring = audit_zero_and_white_noise_fpr(
            ring_model, thresholds={"cal_th": 0.5}, noise_std=0.05, n_samples=10, seed=42
        )
        self.assertEqual(set(res_pos.keys()), set(res_ring.keys()))

        # Strong negative bias -> flagged=False
        mlp.W1.fill(0.0)
        mlp.W2.fill(0.0)
        mlp.W3.fill(0.0)
        mlp.b1.fill(0.0)
        mlp.b2.fill(0.0)
        mlp.b3[0] = -4.0
        res_neg = audit_planar_zero_and_white_noise_fpr(
            mlp, thresholds={"cal_th": 0.5}, noise_std=0.1, n_samples=40, seed=42
        )
        self.assertFalse(res_neg["flagged"])
        self.assertEqual(res_neg["white_noise_fpr"]["cal_th"], 0.0)

        # preprocess_fn + int8_sim path
        res_i8 = audit_planar_zero_and_white_noise_fpr(
            mlp,
            thresholds={"cal_th": 0.5},
            input_shape=(6,),
            noise_std=0.1,
            n_samples=20,
            seed=7,
            preprocess_fn=lambda x: np.concatenate([x, -x], axis=1),
            use_int8_sim=True,
        )
        self.assertTrue(res_i8["use_int8_sim"])
        self.assertEqual(res_i8["sim_eval_scope"], "SIMULATED_INT8_EVAL")

        # Validation errors
        for bad_th in ({}, {"a": float("nan")}, {"a": True}, {"a": 1.5}, {"": 0.5}):
            with self.assertRaises(ValueError):
                audit_planar_zero_and_white_noise_fpr(mlp, thresholds=bad_th)  # type: ignore[arg-type]
        for bad_ns in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                audit_planar_zero_and_white_noise_fpr(mlp, thresholds={"a": 0.5}, noise_std=bad_ns)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_planar_zero_and_white_noise_fpr(mlp, thresholds={"a": 0.5}, n_samples=0)
        with self.assertRaises(ValueError):
            audit_planar_zero_and_white_noise_fpr(mlp, thresholds={"a": 0.5}, fpr_warn_level=1.2)
        with self.assertRaises(ValueError):
            audit_planar_zero_and_white_noise_fpr(mlp, thresholds={"a": 0.5}, prob_zero_warn=-0.1)
        with self.assertRaises(ValueError):
            audit_planar_zero_and_white_noise_fpr(mlp, thresholds={"a": 0.5}, input_shape=(4,))

    def test_evaluate_planar_calibrated_wires_thresholds(self) -> None:
        rng = np.random.default_rng(29)
        d_in = 12
        mlp = TinyPlanarMLP(d_in=d_in, h1=8, h2=6, seed=29)
        X_va = rng.normal(0.0, 0.2, size=(40, d_in))
        y_va = np.array([0] * 20 + [1] * 20, dtype=np.int64)
        sids_va = np.array([3] * 20 + [3] * 20, dtype=np.int64)
        X_te = rng.normal(0.0, 0.2, size=(30, d_in))
        y_te = np.array([0] * 15 + [1] * 15, dtype=np.int64)
        sids_te = np.array([4] * 30, dtype=np.int64)
        X_va[y_va == 1, :3] += 1.5
        X_te[y_te == 1, :3] += 1.5
        mlp.fit(
            X_va, y_va, np.full(40, -1), np.full(40, -1), np.zeros((40, 3)), X_va, y_va,
            epochs=25, early_stop_metric="val_loss", seed=29,
        )

        ev = evaluate_planar_calibrated(
            mlp, X_va, y_va, sids_va, X_te, y_te, te_shape_ids=sids_te,
            alpha=0.05, threshold_key="shape_max95_Mval", use_int8_sim=True, return_raw_scores=True,
        )
        self.assertEqual(ev["sim_eval_scope"], "SIMULATED_INT8_EVAL")
        self.assertLessEqual(ev["thresholds"]["val_th_95"], ev["thresholds"]["shape_max95_Mval"])
        self.assertIn("raw_pos_scores", ev["diagnostics"])
        self.assertIn("raw_neg_scores", ev["diagnostics"])
        self.assertGreaterEqual(ev["diagnostics"]["auroc"], 0.90)


if __name__ == "__main__":
    unittest.main()
