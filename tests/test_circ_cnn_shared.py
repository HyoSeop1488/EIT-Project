"""Unit tests for `src/circ_cnn_shared.py` (`SharedEquivCircCNN` & multi-shape calibration).

Run via:
    ./.venv_eit/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest

import numpy as np

from src.circ_cnn_shared import (
    ESTIMATED_INT8_BYTES_TAG,
    SIMULATED_INT8_EVAL_TAG,
    SharedEquivCircCNN,
    audit_zero_and_white_noise_fpr,
    conformal_quantile,
    evaluate_threshold_diagnostics,
    expand_opp8_to_ring16,
    fit_null_thresholds,
    fit_w3a_wn_q95_max_threshold,
    make_ring_tensor,
)


class TestRingTensorAndExpansion(unittest.TestCase):
    def test_expand_opp8_antiparallel_and_shift_consistency(self):
        rng = np.random.default_rng(101)
        x_opp = rng.normal(size=(5, 8, 12))
        r16 = expand_opp8_to_ring16(x_opp)
        self.assertEqual(r16.shape, (5, 16, 12))

        # Exact antiparallel symmetry: roll(8) == -roll(6 along channel axis)
        err_anti = float(np.max(np.abs(np.roll(r16, shift=8, axis=1) - (-np.roll(r16, shift=6, axis=-1)))))
        self.assertEqual(err_anti, 0.0)

        # Single-step excitation shift consistency across the 8->16 wrap seam
        x_opp_s1 = np.empty_like(x_opp)
        x_opp_s1[:, :7, :] = x_opp[:, 1:, :]
        x_opp_s1[:, 7, :] = -np.roll(x_opp[:, 0, :], shift=6, axis=-1)
        r16_s1 = expand_opp8_to_ring16(x_opp_s1)
        err_shift = float(np.max(np.abs(r16_s1 - np.roll(r16, shift=-1, axis=1))))
        self.assertEqual(err_shift, 0.0)

    def test_make_ring_tensor_no_implicit_l2_and_optional_flag(self):
        rng = np.random.default_rng(102)
        X_opp = rng.normal(scale=3.7, size=(4, 192))
        R_opp = make_ring_tensor(X_opp, "opp_unique_d8")
        self.assertEqual(R_opp.shape, (4, 16, 24))
        # No implicit L2 normalization: first 8 excitations preserve exact raw entries
        np.testing.assert_array_equal(R_opp[:, :8, :12], X_opp[:, :96].reshape(4, 8, 12))
        np.testing.assert_array_equal(R_opp[:, :8, 12:], X_opp[:, 96:].reshape(4, 8, 12))

        X_sk = rng.normal(scale=2.5, size=(3, 384))
        R_sk = make_ring_tensor(X_sk, "skip5_d6")
        self.assertEqual(R_sk.shape, (3, 16, 24))
        np.testing.assert_array_equal(R_sk[:, :, :12], X_sk[:, :192].reshape(3, 16, 12))

        # Explicit normalize_l2=True scales each input row to unit L2 norm
        X_zero = np.vstack([X_opp, np.zeros((1, 192))])
        R_n = make_ring_tensor(X_zero, "opp_unique_d8", normalize_l2=True)
        for i in range(4):
            re_i = R_n[i, :8, :12].reshape(-1)
            im_i = R_n[i, :8, 12:].reshape(-1)
            self.assertAlmostEqual(float(np.linalg.norm(np.concatenate([re_i, im_i]))), 1.0, places=14)
        self.assertEqual(float(np.max(np.abs(R_n[4]))), 0.0)

    def test_ring_validation_errors(self):
        with self.assertRaises(ValueError):
            expand_opp8_to_ring16(np.zeros((2, 7, 12)))
        with self.assertRaises(ValueError):
            expand_opp8_to_ring16(np.zeros((2, 8, 12), dtype=bool))
        with self.assertRaises(ValueError):
            expand_opp8_to_ring16(np.zeros((2, 8, 12), dtype=np.complex128))
        bad = np.zeros((2, 8, 12))
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            expand_opp8_to_ring16(bad)
        with self.assertRaises(ValueError):
            make_ring_tensor(np.zeros((2, 384)), "opp_unique_d8")
        with self.assertRaises(ValueError):
            make_ring_tensor(np.zeros((2, 192)), "adj_d1")
        with self.assertRaises(ValueError):
            make_ring_tensor(np.zeros((2, 192)), "opp_unique_d8", normalize_l2=1)  # type: ignore[arg-type]
        bad_inf = np.zeros((2, 192))
        bad_inf[1, 5] = np.inf
        with self.assertRaises(ValueError):
            make_ring_tensor(bad_inf, "opp_unique_d8")


class TestSharedEquivCircCNN(unittest.TestCase):
    def _make_perturbed_net(self, hidden_ch: int, seed: int) -> SharedEquivCircCNN:
        rng = np.random.default_rng(seed + 100)
        net = SharedEquivCircCNN(C_in=24, hidden_ch=hidden_ch, Hh=8, k=3, include_xy=True, seed=seed)
        params = net.get_params()
        for k in params:
            if k.startswith("b"):
                params[k] = rng.normal(0.0, 0.2, size=params[k].shape)
        net.set_params(params)
        return net

    def test_cyclic_shift_and_opp8_equivariance_h8_and_h12(self):
        rng = np.random.default_rng(2026)
        th = 2.0 * np.pi / 16.0
        R1 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        X0 = rng.normal(0.0, 1.0, size=(3, 16, 24))
        X_opp = rng.normal(0.0, 1.0, size=(2, 192))
        R_opp = make_ring_tensor(X_opp, "opp_unique_d8")

        for h in (8, 12):
            net = self._make_perturbed_net(h, seed=11 + h)
            out0 = net.predict(X0)
            out1 = net.predict(np.roll(X0, shift=1, axis=1))
            out2 = net.predict(np.roll(X0, shift=2, axis=1))

            self.assertEqual(float(np.max(np.abs(out1["bin"] - out0["bin"]))), 0.0)
            self.assertEqual(float(np.max(np.abs(out1["2cls"] - out0["2cls"]))), 0.0)
            self.assertLessEqual(float(np.max(np.abs(out2["s8"] - np.roll(out0["s8"], shift=1, axis=1)))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(out1["xy"] - out0["xy"] @ R1.T))), 1e-12)

            # Antiparallel opp8 shift symmetry check (roll 8 == antiparallel negate + roll 6 per 12-ch half)
            out_r0 = net.predict(R_opp)
            re_a = -np.roll(R_opp[:, :, :12], shift=6, axis=-1)
            im_a = -np.roll(R_opp[:, :, 12:], shift=6, axis=-1)
            R_opp_anti = np.concatenate([re_a, im_a], axis=-1)
            np.testing.assert_array_equal(np.roll(R_opp, shift=8, axis=1), R_opp_anti)
            out_anti = net.predict(R_opp_anti)
            self.assertEqual(float(np.max(np.abs(out_anti["bin"] - out_r0["bin"]))), 0.0)
            self.assertEqual(float(np.max(np.abs(out_anti["2cls"] - out_r0["2cls"]))), 0.0)
            self.assertLessEqual(
                float(np.max(np.abs(out_anti["s8"] - np.roll(out_r0["s8"], shift=4, axis=1)))),
                1e-12,
            )
            self.assertLessEqual(float(np.max(np.abs(out_anti["xy"] + out_r0["xy"]))), 1e-12)

    def test_central_fd_gradients_all_4_heads_h8_and_h12(self):
        rng = np.random.default_rng(777)
        eps = 1e-6
        X = rng.normal(0.0, 1.0, size=(4, 16, 24))
        yb = np.array([0, 1, 1, 0])
        yc = np.array([-1, 0, 1, -1])
        ys = np.array([-1, 2, 7, -1])
        yxy = rng.uniform(-0.5, 0.5, size=(4, 2))
        kw = dict(
            w_bin=1.0,
            w_2cls=0.6,
            w_s8=0.7,
            w_xy=0.8,
            pos_weight_bin=1.2,
            pos_weight_2cls=1.4,
            weight_decay=1e-3,
        )

        # Full check on H6 (covers every single param); sampled + full-bias check on H8 & H12
        for h, full in ((8, False), (12, False)):
            net = self._make_perturbed_net(h, seed=30 + h)
            _, grads, _ = net.loss_and_grads(X, yb, yc, ys, yxy, **kw)
            max_rel = 0.0
            for k in net.params:
                arr = net.params[k]
                if full or arr.size <= 32:
                    idxs = list(np.ndindex(arr.shape))
                else:
                    flat_idxs = rng.choice(arr.size, size=24, replace=False)
                    idxs = [np.unravel_index(int(fi), arr.shape) for fi in flat_idxs]
                for idx in idxs:
                    orig = float(arr[idx])
                    arr[idx] = orig + eps
                    lp, _, _ = net.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                    arr[idx] = orig - eps
                    lm, _, _ = net.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                    arr[idx] = orig
                    num = (lp - lm) / (2.0 * eps)
                    ana = float(grads[k][idx])
                    rel = abs(ana - num) / max(abs(ana), abs(num), 1e-4)
                    max_rel = max(max_rel, rel)
            self.assertLess(max_rel, 1e-5, f"FD grad check failed for H={h}: {max_rel:.3e}")

        # Complete element-wise check across every parameter of a compact H=4 net
        net_s = self._make_perturbed_net(4, seed=99)
        _, grads_s, _ = net_s.loss_and_grads(X, yb, yc, ys, yxy, **kw)
        max_rel_s = 0.0
        for k, arr in net_s.params.items():
            for idx in np.ndindex(arr.shape):
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp, _, _ = net_s.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                arr[idx] = orig - eps
                lm, _, _ = net_s.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                arr[idx] = orig
                num = (lp - lm) / (2.0 * eps)
                ana = float(grads_s[k][idx])
                max_rel_s = max(max_rel_s, abs(ana - num) / max(abs(ana), abs(num), 1e-4))
        self.assertLess(max_rel_s, 1e-5)

    def test_exact_budget_and_mac_parity_vs_cb3ac82_and_68bb7e0(self):
        fp8 = SharedEquivCircCNN(C_in=24, hidden_ch=8, Hh=8, k=3, include_xy=True).estimate_int8_bytes_and_macs()
        fp12 = SharedEquivCircCNN(C_in=24, hidden_ch=12, Hh=8, k=3, include_xy=True).estimate_int8_bytes_and_macs()

        self.assertEqual(fp8["byte_scope"], ESTIMATED_INT8_BYTES_TAG)
        self.assertEqual(fp8["sim_eval_scope"], SIMULATED_INT8_EVAL_TAG)
        self.assertTrue(fp8["excludes_sram_activations"])

        # Exact verified constants from 68bb7e0 & cb3ac82
        self.assertEqual(fp8["est_int8_bytes_3head"], 1524)
        self.assertEqual(fp8["macs_3head_worst"], 13648)
        self.assertEqual(fp8["est_int8_bytes_4head"], 1684)
        self.assertEqual(fp8["macs_4head_worst"], 14928)
        self.assertEqual(fp12["est_int8_bytes_4head"], 2500)
        self.assertEqual(fp12["macs_4head_worst"], 24528)
        self.assertEqual(fp8, SharedEquivCircCNN(C_in=24, hidden_ch=8, Hh=8, k=3, include_xy=True).footprint())

    def test_int8_sim_sanity_and_get_set_params(self):
        rng = np.random.default_rng(314)
        net = self._make_perturbed_net(8, seed=42)
        X = rng.normal(0.0, 0.8, size=(12, 16, 24))
        out_fp = net.predict(X)
        qp = net.quantize_int8_sim()
        out_i8 = net.forward_int8_sim(X, qp)
        out_i8_auto = net.forward_int8_sim(X)

        for k in ("bin", "2cls", "s8", "xy"):
            self.assertTrue(np.all(np.isfinite(out_i8[k])))
            np.testing.assert_array_equal(out_i8[k], out_i8_auto[k])
            max_abs = float(np.max(np.abs(out_i8[k] - out_fp[k])))
            self.assertLess(max_abs, 0.08, f"int8_sim drift too high on {k}: {max_abs:.4f}")

        # get_params / set_params roundtrip & defensive copy check
        saved = net.get_params()
        saved["W1"][0, 0, 0] += 999.0
        self.assertNotEqual(net.params["W1"][0, 0, 0], saved["W1"][0, 0, 0])

        net2 = SharedEquivCircCNN(C_in=24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=0)
        saved_ok = net.get_params()
        net2.set_params(saved_ok, input_scale=1.5)
        self.assertEqual(net2.input_scale, 1.5)
        with self.assertRaises(ValueError):
            bad = net.get_params()
            del bad["W1"]
            net2.set_params(bad)
        with self.assertRaises(ValueError):
            net2.set_params(saved_ok, input_scale=0.0)
        with self.assertRaises(ValueError):
            net2.predict(np.zeros((2, 15, 24)))
        with self.assertRaises(ValueError):
            SharedEquivCircCNN(k=4)  # even kernel invalid


class TestPureNumpyFitAndCalibration(unittest.TestCase):
    def test_fit_runs_pure_numpy_and_tracks_best_val_loss(self):
        rng = np.random.default_rng(55)
        net = SharedEquivCircCNN(C_in=24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=42)
        X_tr = rng.normal(0.0, 1.0, size=(32, 16, 24))
        X_va = rng.normal(0.0, 1.0, size=(16, 16, 24))
        yb_tr = (np.arange(32) % 2).astype(int)
        yb_va = (np.arange(16) % 2).astype(int)
        yc_tr = np.where(yb_tr == 1, np.arange(32) % 2, -1)
        yc_va = np.where(yb_va == 1, np.arange(16) % 2, -1)
        ys_tr = np.where(yb_tr == 1, np.arange(32) % 8, -1)
        ys_va = np.where(yb_va == 1, np.arange(16) % 8, -1)
        yxy_tr = rng.uniform(-0.5, 0.5, size=(32, 2))
        yxy_va = rng.uniform(-0.5, 0.5, size=(16, 2))

        hist = net.fit(
            X_tr, yb_tr, yc_tr, ys_tr, yxy_tr,
            X_va, yb_va, yc_va, ys_va, yxy_va,
            epochs=3, batch_size=16, lr=1e-2, seed=42,
        )
        self.assertEqual(len(hist), 3)
        for row in hist:
            self.assertTrue(np.isfinite(row["val_loss"]))
            self.assertTrue(0.0 <= row["val_auroc"] <= 1.0)

    def test_fit_null_thresholds_analytical_and_validation(self):
        # 3 validation shapes with 20 nulls each (n=60)
        s0 = np.linspace(0.01, 0.20, 20)
        s1 = np.linspace(0.05, 0.40, 20)
        s2 = np.linspace(0.02, 0.60, 20)
        scores = np.concatenate([s0, s1, s2])
        sids = np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 20)

        cal = fit_null_thresholds(scores, sids, alpha=0.05)
        expected_val = float(np.quantile(scores, 0.95))
        expected_conf = float(np.sort(scores)[int(np.ceil(61 * 0.95)) - 1])  # ceil(57.95)=58 -> idx 57
        expected_smax = float(max(np.quantile(s0, 0.95), np.quantile(s1, 0.95), np.quantile(s2, 0.95)))

        self.assertEqual(cal["n_null"], 60)
        self.assertEqual(cal["n_shapes"], 3)
        self.assertEqual(cal["conformal_rank_k"], 58)
        self.assertFalse(cal["conformal_saturated"])
        self.assertAlmostEqual(cal["val_th_95"], expected_val, places=15)
        self.assertAlmostEqual(cal["conformal_95"], expected_conf, places=15)
        self.assertAlmostEqual(cal["shape_max95_Mval"], expected_smax, places=15)
        self.assertLessEqual(cal["val_th_95"], cal["shape_max95_Mval"])
        self.assertAlmostEqual(conformal_quantile(scores, 0.05), expected_conf, places=15)

        # Validation error cases
        with self.assertRaises(ValueError):
            fit_null_thresholds([], [], alpha=0.05)
        with self.assertRaises(ValueError):
            fit_null_thresholds(np.array([0.1, np.nan]), np.array(["A", "A"]), alpha=0.05)
        with self.assertRaises(ValueError):
            fit_null_thresholds(np.array([0.1, np.inf]), np.array(["A", "A"]), alpha=0.05)
        with self.assertRaises(ValueError):
            fit_null_thresholds(np.array([0.1, 0.2]), np.array(["A", "A"]), alpha=0.0)
        with self.assertRaises(ValueError):
            fit_null_thresholds(np.array([0.1, 0.2]), np.array(["A", "A"]), alpha=1.0)
        with self.assertRaises(ValueError):
            fit_null_thresholds(np.array([0.1, 0.2]), np.array(["A"]), alpha=0.05)
        with self.assertRaises(ValueError):
            conformal_quantile(np.array([True, False]), alpha=0.05)

    def test_evaluate_threshold_diagnostics_and_raw_scores(self):
        pos = np.array([0.4, 0.6, 0.8, 0.9])
        neg = np.array([0.1, 0.2, 0.5, 0.3])
        neg_sids = np.array(["S1", "S1", "S2", "S2"])
        diag = evaluate_threshold_diagnostics(
            pos, neg, threshold=0.5, neg_shape_ids=neg_sids, return_raw_scores=True
        )
        # pos >= 0.5 -> 3/4 = 0.75; neg < 0.5 -> 3/4 = 0.75
        self.assertEqual(diag["recall"], 0.75)
        self.assertEqual(diag["spec"], 0.75)
        self.assertEqual(diag["fpr"], 0.25)
        self.assertEqual(diag["per_shape_spec"], {"S1": 1.0, "S2": 0.5})
        self.assertEqual(diag["per_shape_counts"], {"S1": 2, "S2": 2})
        self.assertAlmostEqual(diag["pos_score_summary"]["min"], 0.4, places=15)
        self.assertAlmostEqual(diag["neg_score_summary"]["max"], 0.5, places=15)
        self.assertAlmostEqual(diag["auroc"], 15.0 / 16.0, places=15)
        np.testing.assert_array_equal(diag["raw_pos_scores"], pos)
        np.testing.assert_array_equal(diag["raw_neg_scores"], neg)

        # Tie-handling check: pairs (0.5>0.2)=1, (0.5==0.5)=0.5, (0.8>0.2)=1, (0.8>0.5)=1 -> 3.5/4 = 0.875
        diag_tie = evaluate_threshold_diagnostics(np.array([0.5, 0.8]), np.array([0.2, 0.5]), threshold=0.5)
        self.assertAlmostEqual(diag_tie["auroc"], 0.875, places=15)

        # Default omits raw score arrays
        diag_slim = evaluate_threshold_diagnostics(pos, neg, threshold=0.5)
        self.assertNotIn("raw_pos_scores", diag_slim)
        self.assertIsNone(diag_slim["per_shape_spec"])

        # Reject invalid inputs
        with self.assertRaises(ValueError):
            evaluate_threshold_diagnostics(pos, neg, threshold=float("nan"))
        with self.assertRaises(ValueError):
            evaluate_threshold_diagnostics(np.array([]), neg, threshold=0.5)


class TestAuditZeroAndWhiteNoiseFPR(unittest.TestCase):
    def _make_biased_net(self, bb2_val: float, seed: int = 7) -> SharedEquivCircCNN:
        net = SharedEquivCircCNN(C_in=24, hidden_ch=8, Hh=8, k=3, include_xy=True, seed=seed)
        params = net.get_params()
        params["bb2"] = np.array([bb2_val], dtype=np.float64)
        net.set_params(params, input_scale=1.25)
        return net

    def test_exact_logit_zero_parity_and_reproducibility(self):
        net = self._make_biased_net(bb2_val=2.25)
        thresholds = {"val_th_95": 0.25, "shape_max95_Mval": 0.60}

        res1 = audit_zero_and_white_noise_fpr(
            net, thresholds, input_shape=(16, 24), noise_std=0.05, n_samples=120, seed=42
        )
        res2 = audit_zero_and_white_noise_fpr(
            net, thresholds, input_shape=(16, 24), noise_std=0.05, n_samples=120, seed=42
        )
        self.assertEqual(res1, res2)

        # Exact parity with direct forward_cache on raw zero tensor
        direct_out, _ = net.forward_cache(np.zeros((1, 16, 24), dtype=np.float64) * net.input_scale)
        expected_logit = float(direct_out["bin"][0])
        expected_prob = float(1.0 / (1.0 + np.exp(-np.clip(expected_logit, -40.0, 40.0))))
        self.assertAlmostEqual(res1["logit_zero"], expected_logit, places=12)
        self.assertAlmostEqual(res1["prob_zero"], expected_prob, places=12)
        self.assertEqual(res1["sim_eval_scope"], "FP64_EVAL")
        self.assertFalse(res1["use_int8_sim"])
        for key in ("min", "p05", "med", "p50", "p95", "max", "mean", "std"):
            self.assertIn(key, res1["white_noise_logit_summary"])
            self.assertIn(key, res1["white_noise_prob_summary"])
        # JSON serializability check
        import json
        json.dumps(res1)

    def test_flagged_true_vs_false_and_threshold_rule(self):
        thresholds = {"val_th_95": 0.50, "shape_max95_Mval": 0.80}

        net_pos = self._make_biased_net(bb2_val=2.5)
        res_pos = audit_zero_and_white_noise_fpr(
            net_pos, thresholds, input_shape=(16, 24), noise_std=0.01, n_samples=100, seed=42
        )
        self.assertGreaterEqual(res_pos["prob_zero"], 0.50)
        self.assertGreater(res_pos["white_noise_fpr"]["val_th_95"], 0.90)
        self.assertTrue(res_pos["flagged"])

        net_neg = self._make_biased_net(bb2_val=-3.5)
        res_neg = audit_zero_and_white_noise_fpr(
            net_neg, thresholds, input_shape=(16, 24), noise_std=0.01, n_samples=100, seed=42
        )
        self.assertLess(res_neg["prob_zero"], 0.50)
        self.assertLessEqual(res_neg["white_noise_fpr"]["val_th_95"], 0.10)
        self.assertLessEqual(res_neg["white_noise_fpr"]["shape_max95_Mval"], 0.10)
        self.assertFalse(res_neg["flagged"])

        # Pure white-noise FPR trigger even when prob_zero < prob_zero_warn
        res_fpr_only = audit_zero_and_white_noise_fpr(
            net_neg,
            {"ultra_low": 0.0},
            input_shape=(16, 24),
            noise_std=0.01,
            n_samples=50,
            seed=42,
            fpr_warn_level=0.10,
            prob_zero_warn=0.50,
        )
        self.assertLess(res_fpr_only["prob_zero"], 0.50)
        self.assertEqual(res_fpr_only["white_noise_fpr"]["ultra_low"], 1.0)
        self.assertTrue(res_fpr_only["flagged"])

    def test_preprocess_fn_and_int8_sim_paths(self):
        net = self._make_biased_net(bb2_val=0.75)
        thresholds = {"val_th_95": 0.40}

        # preprocess_fn maps flat opp_unique_d8 (N, 192) -> scaled ring tensor (N, 16, 24)
        called_shapes = []

        def _pre(x_raw: np.ndarray) -> np.ndarray:
            called_shapes.append(x_raw.shape)
            return make_ring_tensor(x_raw * 2.0, "opp_unique_d8")

        res_fp = audit_zero_and_white_noise_fpr(
            net,
            thresholds,
            input_shape=(192,),
            noise_std=0.02,
            n_samples=64,
            seed=123,
            preprocess_fn=_pre,
            use_int8_sim=False,
        )
        self.assertEqual(called_shapes, [(64, 192)])  # zero probe bypasses preprocess_fn
        self.assertEqual(res_fp["input_shape"], [192])

        res_i8 = audit_zero_and_white_noise_fpr(
            net,
            thresholds,
            input_shape=(192,),
            noise_std=0.02,
            n_samples=64,
            seed=123,
            preprocess_fn=lambda x: make_ring_tensor(x * 2.0, "opp_unique_d8"),
            use_int8_sim=True,
        )
        self.assertTrue(res_i8["use_int8_sim"])
        self.assertEqual(res_i8["sim_eval_scope"], SIMULATED_INT8_EVAL_TAG)
        self.assertTrue(np.isfinite(res_i8["logit_zero"]))
        self.assertTrue(np.isfinite(res_i8["prob_zero"]))
        self.assertLess(abs(res_i8["prob_zero"] - res_fp["prob_zero"]), 0.08)
        self.assertLess(
            abs(res_i8["white_noise_prob_summary"]["mean"] - res_fp["white_noise_prob_summary"]["mean"]),
            0.08,
        )

        # Direct parity of int8_sim prob_zero with model.forward_int8_sim
        direct_i8 = net.forward_int8_sim(np.zeros((1, 16, 24), dtype=np.float64))
        self.assertAlmostEqual(res_i8["prob_zero"], float(direct_i8["bin"][0]), places=12)

        # input_shape=None defaults to (16, model.C_in)
        res_def = audit_zero_and_white_noise_fpr(net, thresholds, noise_std=0.01, n_samples=16, seed=0)
        self.assertEqual(res_def["input_shape"], [16, 24])

    def test_validation_errors(self):
        net = self._make_biased_net(bb2_val=0.0)
        ok_th = {"val_th_95": 0.5}

        with self.assertRaises(TypeError):
            audit_zero_and_white_noise_fpr("not_a_model", ok_th, (16, 24), 0.01)  # type: ignore[arg-type]
        for bad_th in (
            {},
            {"a": -0.01},
            {"a": 1.01},
            {"a": float("nan")},
            {"a": float("inf")},
            {"a": True},
            {"": 0.5},
        ):
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, bad_th, (16, 24), 0.01)  # type: ignore[arg-type]
        for bad_std in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), bad_std)  # type: ignore[arg-type]
        for bad_n in (0, -5, True, 10.5):
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, n_samples=bad_n)  # type: ignore[arg-type]
        for bad_seed in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, seed=bad_seed)  # type: ignore[arg-type]
        for bad_w in (-0.01, 1.01, float("nan"), True):
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, fpr_warn_level=bad_w)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, prob_zero_warn=bad_w)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_zero_and_white_noise_fpr(net, ok_th, (16, 12), 0.01)  # mismatch w/o preprocess_fn
        with self.assertRaises(ValueError):
            audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, use_int8_sim=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_zero_and_white_noise_fpr(net, ok_th, (16, 24), 0.01, preprocess_fn="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            audit_zero_and_white_noise_fpr(
                net, ok_th, (16, 24), 0.01, use_int8_sim=True, qparams={"W1": None}  # type: ignore[dict-item]
            )


class TestSharedEquivCircCNNSideChannel(unittest.TestCase):
    def test_extra_2cls_dim_parity_footprint_and_validation(self):
        rng = np.random.default_rng(88)
        base = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, seed=5)
        ext = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=5)

        # Bit-identical trunk, bin, s8, xy initial params
        for k in base.params:
            if k != "Wc1":
                np.testing.assert_array_equal(base.params[k], ext.params[k])
        self.assertEqual(ext.params["Wc1"].shape, (18, 8))

        # Exact footprint delta: +16 weights (+16 B int8 weights, +16 MACs)
        fp_b = base.estimate_int8_bytes_and_macs()
        fp_e = ext.estimate_int8_bytes_and_macs()
        self.assertEqual(fp_e["est_int8_bytes_4head"] - fp_b["est_int8_bytes_4head"], 16)
        self.assertEqual(fp_e["est_int8_bytes_4head"], 1700)
        self.assertEqual(fp_e["macs_4head_worst"] - fp_b["macs_4head_worst"], 16)
        self.assertEqual(fp_e["macs_4head_worst"], 14944)

        X = rng.normal(size=(4, 16, 24))
        Xe = rng.normal(size=(4, 2))
        ob = base.predict(X)
        oe = ext.predict(X, X_extra=Xe)
        # bin, s8, xy never consume X_extra -> exact bit parity
        np.testing.assert_array_equal(oe["bin"], ob["bin"])
        np.testing.assert_array_equal(oe["s8"], ob["s8"])
        np.testing.assert_array_equal(oe["xy"], ob["xy"])

        # Cyclic shift equivariance holds identically with extra_2cls_dim=2
        th = 2.0 * np.pi / 16.0
        R1 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        oe1 = ext.predict(np.roll(X, shift=1, axis=1), X_extra=Xe)
        oe2 = ext.predict(np.roll(X, shift=2, axis=1), X_extra=Xe)
        self.assertEqual(float(np.max(np.abs(oe1["bin"] - oe["bin"]))), 0.0)
        self.assertLessEqual(float(np.max(np.abs(oe1["2cls"] - oe["2cls"]))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(oe2["s8"] - np.roll(oe["s8"], shift=1, axis=1)))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(oe1["xy"] - oe["xy"] @ R1.T))), 1e-12)

        # int8_sim parity & white-noise audit compatibility
        oe_i8 = ext.forward_int8_sim(X, X_extra=Xe)
        for k in ("bin", "2cls", "s8", "xy"):
            self.assertTrue(np.all(np.isfinite(oe_i8[k])))
            self.assertLess(float(np.max(np.abs(oe_i8[k] - oe[k]))), 0.08)
        aud = audit_zero_and_white_noise_fpr(ext, {"th": 0.5}, noise_std=0.02, n_samples=32, use_int8_sim=True, seed=1)
        self.assertIn("prob_zero", aud)
        self.assertIn("th", aud["white_noise_fpr"])

        # Validation errors
        with self.assertRaises(ValueError):
            SharedEquivCircCNN(extra_2cls_dim=-1)
        with self.assertRaises(ValueError):
            SharedEquivCircCNN(extra_2cls_dim=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            base.predict(X, X_extra=Xe)  # disallowed when extra_2cls_dim==0
        with self.assertRaises(ValueError):
            ext.predict(X)  # required when extra_2cls_dim>0
        with self.assertRaises(ValueError):
            ext.predict(X, X_extra=np.zeros((4, 3)))
        bad_ex = Xe.copy()
        bad_ex[0, 0] = np.nan
        with self.assertRaises(ValueError):
            ext.predict(X, X_extra=bad_ex)

    def test_extra_2cls_dim_central_fd_gradients(self):
        rng = np.random.default_rng(1234)
        eps = 1e-6
        ext = SharedEquivCircCNN(C_in=24, hidden_ch=6, Hh=6, k=3, include_xy=True, extra_2cls_dim=2, seed=17)
        X = rng.normal(size=(4, 16, 24))
        Xe = rng.normal(size=(4, 2))
        yb = np.array([0, 1, 1, 0])
        yc = np.array([-1, 0, 1, -1])
        ys = np.array([-1, 3, 6, -1])
        yxy = rng.uniform(-0.4, 0.4, size=(4, 2))
        kw = dict(X_extra=Xe, w_bin=1.0, w_2cls=1.5, w_s8=0.7, w_xy=0.8, pos_weight_bin=1.1, pos_weight_2cls=1.3, weight_decay=1e-3)

        _, grads, _ = ext.loss_and_grads(X, yb, yc, ys, yxy, **kw)
        max_rel = 0.0
        for k in ("Wc1", "Wc2", "bc1", "bc2", "W1", "W2"):
            arr = ext.params[k]
            idxs = list(np.ndindex(arr.shape)) if arr.size <= 32 else [
                np.unravel_index(int(fi), arr.shape) for fi in rng.choice(arr.size, size=20, replace=False)
            ]
            for idx in idxs:
                orig = float(arr[idx])
                arr[idx] = orig + eps
                lp, _, _ = ext.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                arr[idx] = orig - eps
                lm, _, _ = ext.loss_and_grads(X, yb, yc, ys, yxy, **kw)
                arr[idx] = orig
                num = (lp - lm) / (2.0 * eps)
                ana = float(grads[k][idx])
                max_rel = max(max_rel, abs(ana - num) / max(abs(ana), abs(num), 1e-4))
        self.assertLess(max_rel, 1e-5)


class TestW3aThresholdCalibration(unittest.TestCase):
    def test_w3a_formula_disjoint_seed_and_parity(self):
        rng = np.random.default_rng(321)
        net = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=13)
        fp_before = net.estimate_int8_bytes_and_macs()
        null_scores = rng.uniform(0.01, 0.25, size=64)
        sids = np.full(64, 3, dtype=np.int64)
        noise_std = 0.02
        wn_cal_n = 500
        cal_seed = 55442
        eval_seed = 9442

        # Exact expected conformal_95 & Q_0.95(wn_cal) using int8_sim
        qp = net.quantize_int8_sim()
        expected_conf = conformal_quantile(null_scores, alpha=0.05)
        X_cal = np.random.default_rng(cal_seed).normal(0.0, noise_std, size=(wn_cal_n, 16, 24))
        p_cal = net.forward_int8_sim(X_cal, qparams=qp, X_extra=np.zeros((wn_cal_n, 2)))["bin"]
        expected_wn_q95 = float(np.quantile(p_cal, 0.95))
        expected_th = max(expected_conf, expected_wn_q95)

        res1 = fit_w3a_wn_q95_max_threshold(
            net,
            null_scores,
            sids,
            noise_std=noise_std,
            alpha=0.05,
            wn_cal_n=wn_cal_n,
            cal_seed=cal_seed,
            use_int8_sim=True,
            qparams=qp,
            disjoint_from_seeds=(42, eval_seed, 29442),
        )
        res2 = fit_w3a_wn_q95_max_threshold(
            net,
            null_scores,
            sids,
            noise_std=noise_std,
            alpha=0.05,
            wn_cal_n=wn_cal_n,
            cal_seed=cal_seed,
            use_int8_sim=True,
            qparams=qp,
            disjoint_from_seeds=(42, eval_seed, 29442),
        )
        self.assertEqual(res1["threshold"], res2["threshold"])
        self.assertAlmostEqual(res1["conformal_95"], expected_conf, places=15)
        self.assertAlmostEqual(res1["wn_cal_q95"], expected_wn_q95, places=12)
        self.assertAlmostEqual(res1["threshold"], expected_th, places=12)
        self.assertEqual(res1["policy"], "w3a_wn_q95_max")
        self.assertEqual(res1["extra_model_bytes"], 0)
        self.assertEqual(res1["extra_runtime_macs"], 0)
        self.assertEqual(res1["base_thresholds"], fit_null_thresholds(null_scores, sids, alpha=0.05))
        self.assertEqual(net.estimate_int8_bytes_and_macs(), fp_before)

        # Verify both binding branches: conformal_95 wins when null tail is high
        high_null = np.full(64, 0.90)
        res_conf = fit_w3a_wn_q95_max_threshold(
            net, high_null, sids, noise_std=noise_std, wn_cal_n=64, cal_seed=cal_seed, qparams=qp
        )
        self.assertEqual(res_conf["binding_source"], "conformal_95")
        self.assertAlmostEqual(res_conf["threshold"], 0.90, places=15)

        # Verify wn_cal_q95 wins when null scores are near zero
        low_null = np.full(64, 0.001)
        res_wn = fit_w3a_wn_q95_max_threshold(
            net, low_null, sids, noise_std=noise_std, wn_cal_n=wn_cal_n, cal_seed=cal_seed, qparams=qp
        )
        self.assertEqual(res_wn["binding_source"], "wn_cal_q95")
        self.assertAlmostEqual(res_wn["threshold"], expected_wn_q95, places=12)

        # Disjoint seed guard & invalid-input errors
        with self.assertRaises(ValueError):
            fit_w3a_wn_q95_max_threshold(
                net, null_scores, sids, noise_std=noise_std, cal_seed=eval_seed, disjoint_from_seeds=(42, eval_seed)
            )
        with self.assertRaises(ValueError):
            fit_w3a_wn_q95_max_threshold(
                net, null_scores, sids, noise_std=-0.1, cal_seed=cal_seed
            )
        with self.assertRaises(ValueError):
            fit_w3a_wn_q95_max_threshold(
                net, null_scores, sids, noise_std=noise_std, wn_cal_n=0, cal_seed=cal_seed
            )
        with self.assertRaises(ValueError):
            fit_w3a_wn_q95_max_threshold(
                net, null_scores, sids, noise_std=noise_std, cal_seed=-1
            )
        with self.assertRaises(ValueError):
            fit_w3a_wn_q95_max_threshold(
                net, null_scores, sids, noise_std=noise_std, alpha=1.0, cal_seed=cal_seed
            )
        with self.assertRaises(TypeError):
            fit_w3a_wn_q95_max_threshold(
                "not_a_model", null_scores, sids, noise_std=noise_std  # type: ignore[arg-type]
            )

    def test_w3a_fp64_path_and_non_bin_heads_untouched(self):
        rng = np.random.default_rng(77)
        net = SharedEquivCircCNN(C_in=24, hidden_ch=8, include_xy=True, extra_2cls_dim=2, seed=21)
        X = rng.normal(size=(4, 16, 24))
        Xe = rng.normal(size=(4, 2))
        out_before = net.predict(X, X_extra=Xe)

        null_scores = rng.uniform(0.05, 0.2, size=32)
        sids = np.zeros(32, dtype=np.int64)
        res_fp = fit_w3a_wn_q95_max_threshold(
            net, null_scores, sids, noise_std=0.02, wn_cal_n=64, cal_seed=12345, use_int8_sim=False
        )
        self.assertEqual(res_fp["sim_eval_scope"], "FP64_EVAL")
        X_cal = np.random.default_rng(12345).normal(0.0, 0.02, size=(64, 16, 24))
        p_cal = net.predict(X_cal, X_extra=np.zeros((64, 2)))["bin"]
        self.assertAlmostEqual(res_fp["wn_cal_q95"], float(np.quantile(p_cal, 0.95)), places=12)

        # Calibration never mutates model weights or non-bin heads
        out_after = net.predict(X, X_extra=Xe)
        for k in ("bin", "2cls", "s8", "xy"):
            np.testing.assert_array_equal(out_before[k], out_after[k])

    def test_run_gate0_eval_ring_legacy_vs_w3a_contract(self):
        from pathlib import Path
        from src.dataset_schema import load_gate0_dataset
        from eidors_pipeline.run_gate0_dual_eval import _eval_ring_dataset

        p = Path("eidors_pipeline/data/gate0_dual/gate0_cranial_ring.npz")
        if not p.exists():
            self.skipTest("gate0_cranial_ring.npz not present")
        ds = load_gate0_dataset(p)
        m_leg, _ = _eval_ring_dataset(
            ds, "cranial_ring", "opp_unique_d8", seed=42, ring_mode="b1_w15", th_policy="legacy", wn_samples=64
        )
        m_w3a, _ = _eval_ring_dataset(
            ds, "cranial_ring", "opp_unique_d8", seed=42, ring_mode="b1_w15", th_policy="w3a_wn_q95_max", wn_samples=64, wn_cal_n=500
        )
        self.assertNotIn("th_policy", m_leg)
        self.assertEqual(m_w3a["th_policy"], "w3a_wn_q95_max")
        self.assertNotEqual(m_w3a["wn_cal_seed"], m_w3a["wn_audit_seed"])
        self.assertNotEqual(m_w3a["wn_cal_seed"], m_w3a["wn_unseen_seed"])
        self.assertNotEqual(m_w3a["wn_audit_seed"], m_w3a["wn_unseen_seed"])
        # Non-threshold heads & footprint remain bit-identical
        for k in ("auroc_i8", "bal2_i8", "bal2_fp64", "auroc_2cls", "sector8_acc", "sector8_pm1", "pe_median_mm", "total_est_bytes_4head", "macs_est"):
            self.assertEqual(m_leg[k], m_w3a[k])

    def test_run_gate0_eval_symtable_no_undefined_names(self):
        import builtins
        import symtable
        from pathlib import Path

        src_path = Path("eidors_pipeline/run_gate0_dual_eval.py")
        source = src_path.read_text(encoding="utf-8")
        mod_table = symtable.symtable(source, str(src_path), "exec")

        module_defined = {
            sym.get_name()
            for sym in mod_table.get_symbols()
            if sym.is_assigned() or sym.is_imported() or sym.is_namespace()
        } | set(dir(builtins)) | {
            "__name__",
            "__file__",
            "__doc__",
            "__package__",
            "__spec__",
            "__builtins__",
        }

        targets = ("_eval_ring_dataset", "_eval_planar_dataset", "main")
        target_tables = {
            child.get_name(): child
            for child in mod_table.get_children()
            if child.get_type() == "function" and child.get_name() in targets
        }
        self.assertEqual(set(target_tables.keys()), set(targets))

        undefined = {}
        for fn_name, fn_table in target_tables.items():
            stack = [fn_table]
            missing = set()
            while stack:
                tbl = stack.pop()
                for sym in tbl.get_symbols():
                    if sym.is_referenced() and sym.is_global() and sym.get_name() not in module_defined:
                        missing.add(sym.get_name())
                stack.extend(tbl.get_children())
            if missing:
                undefined[fn_name] = sorted(missing)

        self.assertEqual(undefined, {}, f"Undefined global references found: {undefined}")


if __name__ == "__main__":
    unittest.main()
