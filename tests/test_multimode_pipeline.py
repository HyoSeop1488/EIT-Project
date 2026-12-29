"""Unit tests for Gate 0 dataset schema, anti-leakage splits, and unified multi-mode pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dataset_schema import (
    Gate0Dataset,
    load_gate0_dataset,
    save_gate0_npz,
    split_disjoint_subjects,
    validate_gate0_dataset,
)
from src.multimode_pipeline import export_dl_tensors, train_and_evaluate_mode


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
        self.assertEqual(art.metrics["bytes_scope"], "ESTIMATED_INT8_BYTES")
        self.assertEqual(art.metrics["eval_scope"], "SIMULATED_INT8_EVAL")

        dl = export_dl_tensors(ds, art.U_nuis, ds.subject_id == 4)
        self.assertEqual(dl["X_ring"].shape[0], 20)
        self.assertEqual(dl["mask_3d"].shape, (20, 16, 16))


if __name__ == "__main__":
    unittest.main()
