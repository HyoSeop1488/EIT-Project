"""Unit tests for planar 4x4 surface-projected CEM electrodes & Gate 0 schema extensions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.dataset_schema import Gate0Dataset, load_gate0_dataset, save_gate0_npz
from src.fvm3d_cem import (
    admittivity,
    assemble_fvm_cem_complex,
    build_fvm_grid,
    build_planar_patch_4x4_electrodes,
    collect_all_exposed_faces,
    solve_all_electrodes_fvm3d,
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


if __name__ == "__main__":
    unittest.main()
