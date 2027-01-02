"""Tests for `FrameSource`, `FileReplaySource`, `SerialStreamSource`, and upload security."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from App.backend.constants import GATE0_DATA_REL, MAX_UPLOAD_BYTES, REPO_ROOT, TEST_SIDS
from App.backend.frame_source import (
    FileReplaySource,
    SerialStreamSource,
    SourceRegistry,
    UploadValidationError,
    validate_and_parse_csv_upload,
    validate_and_parse_json_upload,
    validate_and_parse_npz_upload,
)


def _make_valid_npz_bytes(
    *,
    n_samples: int = 2,
    m_ch: int = 192,
    protocol: str = "skip5_d6",
    mode: str = "extremity",
    sub_anatomy: str = "thigh",
    sensor_type: str = "ring_g2a",
    inject_nan: bool = False,
) -> bytes:
    rng = np.random.default_rng(123)
    v10 = rng.normal(1.0, 0.05, size=(n_samples, m_ch)) + 1j * rng.normal(0.0, 0.01, size=(n_samples, m_ch))
    v100 = rng.normal(1.0, 0.05, size=(n_samples, m_ch)) + 1j * rng.normal(0.0, 0.01, size=(n_samples, m_ch))
    vr10 = v10[0:1].copy()
    vr100 = v100[0:1].copy()
    if inject_nan:
        v10[0, 0] = complex(float("nan"), 0.0)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        V_10k=v10,
        V_100k=v100,
        V_ref_10k=vr10,
        V_ref_100k=vr100,
        label_bin=np.zeros((n_samples,), dtype=np.int64),
        label_2cls=np.full((n_samples,), -1, dtype=np.int64),
        sector8=np.full((n_samples,), -1, dtype=np.int64),
        lesion_xyz_r=np.zeros((n_samples, 4), dtype=np.float64),
        mask_3d=np.zeros((n_samples, 2, 2), dtype=np.uint8),
        anatomy_slice=np.zeros((2, 2), dtype=np.uint8),
        meta_shift=np.zeros((n_samples, 3), dtype=np.float64),
        subject_id=np.zeros((n_samples,), dtype=np.int64),
        mode=np.array(mode),
        sub_anatomy=np.array(sub_anatomy),
        protocol=np.array(protocol),
        sensor_type=np.array(sensor_type),
        provenance=np.array("UNIT_TEST"),
    )
    return buf.getvalue()


def _make_valid_json_bytes(*, m_ch: int = 96, protocol: str = "opp_unique_d8", anatomy: str = "thigh_ring") -> bytes:
    rng = np.random.default_rng(77)
    arr = rng.normal(1.0, 0.05, size=(m_ch,))
    payload = {
        "protocol": protocol,
        "anatomy": anatomy,
        "input_rel_order": False,
        "V_10k": {"real": arr.tolist(), "imag": [0.0] * m_ch},
        "V_100k": {"real": (arr * 1.01).tolist(), "imag": [0.01] * m_ch},
        "V_ref_10k": {"real": arr.tolist(), "imag": [0.0] * m_ch},
        "V_ref_100k": {"real": arr.tolist(), "imag": [0.0] * m_ch},
    }
    return json.dumps(payload).encode("utf-8")


def _make_valid_csv_bytes(
    *,
    m_ch: int = 96,
    include_header_context: bool = True,
    protocol: str = "opp_unique_d8",
    anatomy: str = "calf_ring",
    inject_nan: bool = False,
) -> bytes:
    lines = []
    if include_header_context:
        lines.append(f"# protocol={protocol}")
        lines.append(f"# anatomy={anatomy}")
    lines.append(
        "V_10k_re,V_10k_im,V_100k_re,V_100k_im,V_ref_10k_re,V_ref_10k_im,V_ref_100k_re,V_ref_100k_im"
    )
    for i in range(m_ch):
        v = "nan" if (inject_nan and i == 3) else f"{1.0 + 0.001 * i:.6f}"
        lines.append(f"{v},0.01,{1.01 + 0.001 * i:.6f},0.02,{1.0 + 0.001 * i:.6f},0.01,{1.0 + 0.001 * i:.6f},0.01")
    return "\n".join(lines).encode("utf-8")


class TestFrameSourceAdapter(unittest.TestCase):
    def test_serial_stream_source_stub_raises_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError) as ctx:
            SerialStreamSource()
        self.assertIn("out of scope", str(ctx.exception).lower())

    def test_file_replay_source_defaults_to_test_split_and_std_order(self) -> None:
        src = FileReplaySource.from_repo("thigh_ring", "skip5_d6")
        self.assertEqual(src.split_filter, "test")
        f0 = src.get_frame(0)
        self.assertIn(f0.subject_id, TEST_SIDS)
        self.assertEqual(f0.split, "TEST")
        self.assertFalse(f0.input_rel_order)
        self.assertEqual(f0.V_10k.shape, (192,))

        # Clamped deterministic stepping
        self.assertEqual(src.prev_frame().frame_index, 0)
        self.assertEqual(src.next_frame().frame_index, 1)
        last = src.seek(src.frame_count - 1)
        self.assertEqual(last.frame_index, src.frame_count - 1)
        self.assertEqual(src.next_frame().frame_index, src.frame_count - 1)

        with self.assertRaises(IndexError):
            src.seek(src.frame_count)

        # Split switching exposes TRAIN / VAL / TEST tags
        src.set_split_filter("train")
        self.assertEqual(src.get_frame(0).split, "TRAIN")
        src.set_split_filter("all")
        self.assertGreater(src.frame_count, 160)


class TestUploadValidation(unittest.TestCase):
    def test_valid_npz_uploads_both_protocols(self) -> None:
        b192 = _make_valid_npz_bytes(m_ch=192, protocol="skip5_d6", sub_anatomy="thigh")
        ds1, pair1 = validate_and_parse_npz_upload(b192, "my_thigh_skip5.npz")
        self.assertEqual(pair1, "thigh_ring")
        self.assertEqual(ds1.protocol, "skip5_d6")
        self.assertEqual(ds1.V_10k.shape[1], 192)

        b96 = _make_valid_npz_bytes(m_ch=96, protocol="opp_unique_d8", mode="cranial", sub_anatomy="")
        ds2, pair2 = validate_and_parse_npz_upload(b96, "my_cranial.npz")
        self.assertEqual(pair2, "cranial_ring")
        self.assertEqual(ds2.protocol, "opp_unique_d8")
        self.assertEqual(ds2.V_10k.shape[1], 96)

    def test_valid_json_and_csv_uploads_with_context(self) -> None:
        jb = _make_valid_json_bytes(m_ch=96, protocol="opp_unique_d8", anatomy="thigh_ring")
        jf = validate_and_parse_json_upload(jb, "frame.json")
        self.assertEqual(jf["anatomy"], "thigh_ring")
        self.assertEqual(jf["V_10k"].shape, (96,))

        cb = _make_valid_csv_bytes(m_ch=96, include_header_context=True)
        cf = validate_and_parse_csv_upload(cb, "frame.csv")
        self.assertEqual(cf["anatomy"], "calf_ring")
        self.assertEqual(cf["V_100k"].shape, (96,))

        cb_no_ctx = _make_valid_csv_bytes(m_ch=96, include_header_context=False)
        cf2 = validate_and_parse_csv_upload(
            cb_no_ctx,
            "frame2.csv",
            overrides={"protocol": "opp_unique_d8", "anatomy": "forearm_ring"},
        )
        self.assertEqual(cf2["anatomy"], "forearm_ring")

    def test_reject_oversized_empty_and_unsupported_ext(self) -> None:
        with self.assertRaises(UploadValidationError) as ctx_big:
            validate_and_parse_npz_upload(b"\x00" * (MAX_UPLOAD_BYTES + 1), "huge.npz")
        self.assertEqual(ctx_big.exception.status_code, 413)
        self.assertEqual(ctx_big.exception.code, "UPLOAD_TOO_LARGE")

        with self.assertRaises(UploadValidationError) as ctx_empty:
            validate_and_parse_npz_upload(b"", "empty.npz")
        self.assertEqual(ctx_empty.exception.code, "EMPTY_UPLOAD")

        with tempfile.TemporaryDirectory() as tmp:
            reg = SourceRegistry(data_dir=REPO_ROOT / GATE0_DATA_REL, upload_dir=Path(tmp))
            with self.assertRaises(UploadValidationError) as ctx_ext:
                reg.register_upload("model.pkl", b"dummy")
            self.assertEqual(ctx_ext.exception.code, "UNSUPPORTED_FORMAT")

    def test_reject_pickled_npz(self) -> None:
        buf = io.BytesIO()
        np.savez(buf, V_10k=np.array([{"evil": 1}], dtype=object))
        with self.assertRaises(UploadValidationError) as ctx:
            validate_and_parse_npz_upload(buf.getvalue(), "pickle_attack.npz")
        self.assertEqual(ctx.exception.code, "PICKLE_FORBIDDEN")

    def test_reject_nan_inf_across_formats(self) -> None:
        # NPZ NaN
        bad_npz = _make_valid_npz_bytes(m_ch=192, protocol="skip5_d6", inject_nan=True)
        with self.assertRaises(UploadValidationError):
            validate_and_parse_npz_upload(bad_npz, "nan_sample.npz")

        # JSON NaN / Infinity token
        bad_json = _make_valid_json_bytes().replace(b"0.0", b"NaN", 1)
        with self.assertRaises(UploadValidationError) as ctx_j:
            validate_and_parse_json_upload(bad_json, "nan.json")
        self.assertEqual(ctx_j.exception.code, "NON_FINITE")

        # CSV NaN
        bad_csv = _make_valid_csv_bytes(inject_nan=True)
        with self.assertRaises(UploadValidationError) as ctx_c:
            validate_and_parse_csv_upload(bad_csv, "nan.csv")
        self.assertEqual(ctx_c.exception.code, "NON_FINITE")

    def test_reject_excluded_scope_datasets(self) -> None:
        valid_bytes = _make_valid_npz_bytes(m_ch=96, protocol="opp_unique_d8")
        for bad_name in ("breast_planar.npz", "calf_planar.npz", "thigh_planar_skip5.npz", "thorax_hr.npz"):
            with self.subTest(filename=bad_name):
                with self.assertRaises(UploadValidationError) as ctx:
                    validate_and_parse_npz_upload(valid_bytes, bad_name)
                self.assertEqual(ctx.exception.code, "EXCLUDED_SCOPE")

        planar_sensor = _make_valid_npz_bytes(m_ch=96, protocol="opp_unique_d8", sensor_type="planar_4x4")
        with self.assertRaises(UploadValidationError) as ctx_s:
            validate_and_parse_npz_upload(planar_sensor, "innocent.npz")
        self.assertEqual(ctx_s.exception.code, "EXCLUDED_SCOPE")

    def test_reject_missing_refs_protocol_anatomy_and_bad_channel_count(self) -> None:
        # Missing protocol/anatomy in CSV
        cb_no_ctx = _make_valid_csv_bytes(include_header_context=False)
        with self.assertRaises(UploadValidationError) as ctx_csv:
            validate_and_parse_csv_upload(cb_no_ctx, "no_ctx.csv")
        self.assertEqual(ctx_csv.exception.code, "MISSING_CONTEXT")

        # Missing V_ref_100k in JSON
        j_obj = json.loads(_make_valid_json_bytes().decode("utf-8"))
        del j_obj["V_ref_100k"]
        with self.assertRaises(UploadValidationError) as ctx_ref:
            validate_and_parse_json_upload(json.dumps(j_obj).encode("utf-8"), "no_ref.json")
        self.assertEqual(ctx_ref.exception.code, "MISSING_FIELD")

        # Missing anatomy in JSON
        j_obj2 = json.loads(_make_valid_json_bytes().decode("utf-8"))
        del j_obj2["anatomy"]
        with self.assertRaises(UploadValidationError) as ctx_ana:
            validate_and_parse_json_upload(json.dumps(j_obj2).encode("utf-8"), "no_ana.json")
        self.assertEqual(ctx_ana.exception.code, "MISSING_CONTEXT")

        # Channel count mismatch (M=192 with opp_unique_d8)
        mismatched = _make_valid_npz_bytes(m_ch=192, protocol="opp_unique_d8")
        with self.assertRaises(UploadValidationError) as ctx_m:
            validate_and_parse_npz_upload(mismatched, "mismatch.npz")
        self.assertEqual(ctx_m.exception.code, "INVALID_SHAPE")

    def test_registry_registers_upload_with_upload_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = SourceRegistry(data_dir=REPO_ROOT / GATE0_DATA_REL, upload_dir=Path(tmp))
            summary = reg.register_upload("test_thigh.npz", _make_valid_npz_bytes(m_ch=192, protocol="skip5_d6"))
            self.assertEqual(summary["kind"], "upload")
            self.assertEqual(summary["split_filter"], "all")
            frame = reg.resolve_frame()
            self.assertEqual(frame.split, "UPLOAD")


if __name__ == "__main__":
    unittest.main()
