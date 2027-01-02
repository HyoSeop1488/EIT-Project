"""Parity and fail-closed cache tests for `App/backend/inference.py`."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from App.backend.constants import (
    ALLOWED_RUNS,
    DEFAULT_CACHE_REL,
    ERR_CACHE_INVALID,
    ERR_CACHE_MISSING,
    GATE0_DATA_REL,
    REPO_ROOT,
    SENSOR_TYPE_RING,
    STATE_INVALID_CAL,
    STATE_SENSOR_FAULT,
    SUMMARY_JSON_REL,
    TEST_SIDS,
    bundle_filename,
    dataset_filename,
)
from App.backend.inference import BundleLoadError, InferenceEngine, load_bundle
from App.backend.state_mapper import compute_delta_l

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.circ_cnn_shared import make_ring_tensor
from src.dataset_schema import load_gate0_dataset
from src.multimode_pipeline import (
    apply_pperp_real,
    compute_calibrated_fd_features,
    compute_dataset_rho_perp_2d,
    reorder_std_to_rel_if_needed,
)


class TestCachedBundleParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache_dir = REPO_ROOT / DEFAULT_CACHE_REL
        cls.data_dir = REPO_ROOT / GATE0_DATA_REL
        cls.manifest_path = cls.cache_dir / "manifest.json"
        cls.summary_path = REPO_ROOT / SUMMARY_JSON_REL
        cls.engine = InferenceEngine(cache_dir=cls.cache_dir)

    def test_all_10_bundles_match_manifest_and_summary_json(self) -> None:
        self.assertTrue(self.manifest_path.is_file(), "manifest.json missing")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        summary = json.loads(self.summary_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["n_runs_cached"], 10)
        self.assertEqual(manifest["n_runs_parity_ok"], 10)

        summary_idx = {(r["pair"], r["protocol"]): r for r in summary["results"]}
        manifest_idx = {(r["pair"], r["protocol"]): r for r in manifest["runs"]}

        for pair, protocol in ALLOWED_RUNS:
            with self.subTest(pair=pair, protocol=protocol):
                bundle = load_bundle(pair, protocol, cache_dir=self.cache_dir)
                ref = summary_idx[(pair, protocol)]
                man = manifest_idx[(pair, protocol)]
                self.assertAlmostEqual(round(bundle.th_val, 6), float(ref["th_val"]), places=6)
                self.assertEqual(bundle.th_binding_source, ref["th_binding_source"])
                self.assertTrue(man["parity"]["parity_ok"])

    def test_single_sample_vs_batch_parity_across_all_10_runs(self) -> None:
        for pair, protocol in ALLOWED_RUNS:
            with self.subTest(pair=pair, protocol=protocol):
                bundle = self.engine.get_bundle(pair, protocol)
                ds = load_gate0_dataset(self.data_dir / dataset_filename(pair, protocol))
                m_te = np.isin(ds.subject_id, TEST_SIDS)
                te_idx = np.flatnonzero(m_te)
                self.assertGreater(te_idx.size, 0)

                X_all = reorder_std_to_rel_if_needed(
                    compute_calibrated_fd_features(ds, ci_clip_abs=bundle.ci_clip_abs),
                    protocol=ds.protocol,
                    sensor_type=SENSOR_TYPE_RING,
                    input_rel_order=False,
                )
                X_proj = apply_pperp_real(X_all, bundle.U_nuis)
                R_all = make_ring_tensor(X_proj, protocol=ds.protocol, normalize_l2=False)
                rho_all = compute_dataset_rho_perp_2d(
                    ds,
                    clip_abs=bundle.ci_clip_abs,
                    rho_clip=bundle.rho_clip,
                )
                rho_s = (rho_all - bundle.rho_mu) / bundle.rho_sd
                batch_out = bundle.model.forward_int8_sim(
                    R_all[te_idx],
                    qparams=bundle.qparams,
                    X_extra=rho_s[te_idx],
                )

                # Test first, middle, last held-out frames
                for pos in (0, int(te_idx.size // 2), int(te_idx.size - 1)):
                    idx = int(te_idx[pos])
                    sid = int(ds.subject_id[idx])
                    res = self.engine.infer_frame(
                        pair=pair,
                        protocol=protocol,
                        V_10k=ds.V_10k[idx],
                        V_100k=ds.V_100k[idx],
                        V_ref_10k=ds.V_ref_10k[sid],
                        V_ref_100k=ds.V_ref_100k[sid],
                        scanning=True,
                        input_rel_order=False,
                    )
                    self.assertNotIn(res["state"], (STATE_INVALID_CAL, STATE_SENSOR_FAULT))
                    tel = res["telemetry"]
                    expected_bin = float(batch_out["bin"][pos])
                    expected_2cls = float(batch_out["2cls"][pos])
                    expected_sec8 = int(np.argmax(batch_out["s8"][pos]))
                    expected_dl = compute_delta_l(expected_bin, bundle.th_val)

                    self.assertLessEqual(abs(tel["p_bin"] - expected_bin), 1e-6)
                    self.assertLessEqual(abs(tel["p_2cls"] - expected_2cls), 1e-6)
                    self.assertEqual(tel["sec8"], expected_sec8)
                    self.assertEqual(tel["display_sector"], expected_sec8 + 1)
                    self.assertLessEqual(abs(tel["delta_l"] - expected_dl), 1e-6)

    def test_clean_null_below_energy_floor_passes_without_fault(self) -> None:
        pair, protocol = "thigh_ring", "skip5_d6"
        bundle = self.engine.get_bundle(pair, protocol)
        ds = load_gate0_dataset(self.data_dir / dataset_filename(pair, protocol))
        te_null = np.flatnonzero(np.isin(ds.subject_id, TEST_SIDS) & (ds.label_bin == 0))
        self.assertGreater(te_null.size, 0)
        idx = int(te_null[0])
        sid = int(ds.subject_id[idx])
        # Construct a clean frame very close to V_ref so ||X_proj|| < energy_floor
        # while still remaining non-zero and non-constant (valid raw acquisition)
        v10_quiet = ds.V_ref_10k[sid] * (1.0 + 1e-8)
        v100_quiet = ds.V_ref_100k[sid] * (1.0 + 1e-8)
        res = self.engine.infer_frame(
            pair=pair,
            protocol=protocol,
            V_10k=v10_quiet,
            V_100k=v100_quiet,
            V_ref_10k=ds.V_ref_10k[sid],
            V_ref_100k=ds.V_ref_100k[sid],
            scanning=True,
            input_rel_order=False,
        )
        self.assertNotEqual(res["state"], STATE_SENSOR_FAULT)
        self.assertNotEqual(res["state"], STATE_INVALID_CAL)
        self.assertTrue(res["telemetry"]["below_energy_floor"])
        self.assertLess(res["telemetry"]["energy_norm"], bundle.energy_floor)


class TestFailClosedCache(unittest.TestCase):
    def test_missing_bundle_fails_closed_to_invalid_cal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            engine = InferenceEngine(cache_dir=Path(tmp))
            with self.assertRaises(BundleLoadError) as ctx:
                engine.get_bundle("thigh_ring", "skip5_d6")
            self.assertEqual(ctx.exception.code, ERR_CACHE_MISSING)

            res = engine.infer_frame(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=np.ones((192,), dtype=np.complex128),
                V_100k=np.ones((192,), dtype=np.complex128),
                V_ref_10k=np.ones((192,), dtype=np.complex128),
                V_ref_100k=np.ones((192,), dtype=np.complex128),
                scanning=True,
            )
            self.assertEqual(res["state"], STATE_INVALID_CAL)
            self.assertEqual(res["telemetry"]["error_code"], ERR_CACHE_MISSING)

    def test_corrupt_and_pickled_bundles_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            target = tmp_path / bundle_filename("thigh_ring", "skip5_d6")

            # Corrupt bytes
            target.write_bytes(b"not-a-valid-npz-archive")
            engine = InferenceEngine(cache_dir=tmp_path)
            res_corrupt = engine.infer_frame(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=np.ones((192,), dtype=np.complex128),
                V_100k=np.ones((192,), dtype=np.complex128),
                V_ref_10k=np.ones((192,), dtype=np.complex128),
                V_ref_100k=np.ones((192,), dtype=np.complex128),
                scanning=True,
            )
            self.assertEqual(res_corrupt["state"], STATE_INVALID_CAL)
            self.assertEqual(res_corrupt["telemetry"]["error_code"], ERR_CACHE_INVALID)

            # Pickled object array .npz
            obj_arr = np.array([{"unsafe": 1}], dtype=object)
            np.savez(str(target), bad=obj_arr)
            engine.clear_cache()
            res_pkl = engine.infer_frame(
                pair="thigh_ring",
                protocol="skip5_d6",
                V_10k=np.ones((192,), dtype=np.complex128),
                V_100k=np.ones((192,), dtype=np.complex128),
                V_ref_10k=np.ones((192,), dtype=np.complex128),
                V_ref_100k=np.ones((192,), dtype=np.complex128),
                scanning=True,
            )
            self.assertEqual(res_pkl["state"], STATE_INVALID_CAL)
            self.assertEqual(res_pkl["telemetry"]["error_code"], ERR_CACHE_INVALID)


if __name__ == "__main__":
    unittest.main()
