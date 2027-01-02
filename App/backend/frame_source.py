"""`FrameSource` adapter, `FileReplaySource`, upload validator, and `SerialStreamSource` stub.

Strictly decouples acquisition from preprocessing and inference while keeping
all paths repo-relative and enforcing `allow_pickle=False` and a `25 MB` upload cap.
"""

from __future__ import annotations

import csv
import io
import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from App.backend.constants import (
    ALLOWED_CHANNEL_COUNTS,
    ALLOWED_RUNS,
    DEFAULT_CACHE_REL,
    GATE0_DATA_REL,
    MAX_UPLOAD_BYTES,
    PROTOCOL_CHANNELS,
    PROTOCOLS,
    REPO_ROOT,
    RING_PAIRS,
    SENSOR_TYPE_RING,
    TA2_LABELS,
    TEST_SIDS,
    TRAIN_SIDS,
    VAL_SIDS,
    dataset_filename,
)
from src.dataset_schema import (
    Gate0Dataset,
    load_gate0_dataset,
    validate_gate0_dataset,
)

# Bounded uncommitted upload storage inside App/backend/cache/uploads/
UPLOAD_SUBDIR: str = "uploads"
MAX_UPLOAD_FILES: int = 10
ALLOWED_UPLOAD_EXTENSIONS: Tuple[str, ...] = (".npz", ".csv", ".json")
ALLOWED_SPLIT_FILTERS: Tuple[str, ...] = ("test", "all", "train", "val")

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_EXCLUDED_NAME_TOKENS: Tuple[str, ...] = ("planar", "breast", "thorax_hr")
_CONTEXT_COMMENT_RE = re.compile(r"^\s*#\s*([a-zA-Z0-9_]+)\s*[:=]\s*(.+?)\s*$")


class UploadValidationError(ValueError):
    """Structured upload or inline-frame validation failure."""

    def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = int(status_code)


@dataclass
class FrameData:
    """Single dual-frequency `ring_g2a` frame handed to the inference engine."""

    source_id: str
    frame_index: int
    frame_count: int
    raw_index: int
    anatomy: str
    protocol: str
    sensor_type: str
    subject_id: int
    split: str
    contact_fault: bool
    input_rel_order: bool
    V_10k: np.ndarray
    V_100k: np.ndarray
    V_ref_10k: np.ndarray
    V_ref_100k: np.ndarray
    ground_truth: Dict[str, Any] = field(default_factory=dict)

    def to_meta(self) -> Dict[str, Any]:
        """Return JSON-safe frame metadata (logical IDs only; no local paths)."""
        return {
            "source_id": self.source_id,
            "frame_index": int(self.frame_index),
            "frame_count": int(self.frame_count),
            "raw_index": int(self.raw_index),
            "anatomy": self.anatomy,
            "ta2_label": TA2_LABELS.get(self.anatomy, "UNKNOWN"),
            "protocol": self.protocol,
            "sensor_type": self.sensor_type,
            "subject_id": int(self.subject_id),
            "split": self.split,
            "contact_fault": bool(self.contact_fault),
            "input_rel_order": bool(self.input_rel_order),
            "ground_truth": dict(self.ground_truth) if self.ground_truth else None,
        }


class FrameSource(ABC):
    """Abstract frame acquisition interface decoupling IO from inference."""

    @property
    @abstractmethod
    def source_id(self) -> str:
        """Logical source identifier (never a filesystem path)."""

    @property
    @abstractmethod
    def anatomy(self) -> str:
        """One of `RING_PAIRS`."""

    @property
    @abstractmethod
    def protocol(self) -> str:
        """One of `PROTOCOLS`."""

    @property
    @abstractmethod
    def sensor_type(self) -> str:
        """Sensor geometry identifier (`ring_g2a`)."""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """Number of frames in the active view."""

    @property
    @abstractmethod
    def frame_index(self) -> int:
        """Current cursor index in `[0, frame_count - 1]`."""

    @abstractmethod
    def get_frame(self, index: Optional[int] = None) -> FrameData:
        """Return the frame at `index` (or the current cursor if `None`)."""

    @abstractmethod
    def prev_frame(self) -> FrameData:
        """Step backward deterministically (clamped at 0) and return the frame."""

    @abstractmethod
    def next_frame(self) -> FrameData:
        """Step forward deterministically (clamped at `frame_count - 1`) and return it."""

    @abstractmethod
    def seek(self, index: int) -> FrameData:
        """Jump cursor to `index` (validated against bounds) and return the frame."""

    @abstractmethod
    def summary(self) -> Dict[str, Any]:
        """Return JSON-safe metadata describing this source."""


class SerialStreamSource(FrameSource):
    """Reserved placeholder for future live serial/USB/BLE EIT hardware streaming."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ARG002
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def source_id(self) -> str:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def anatomy(self) -> str:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def protocol(self) -> str:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def sensor_type(self) -> str:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def frame_count(self) -> int:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    @property
    def frame_index(self) -> int:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    def get_frame(self, index: Optional[int] = None) -> FrameData:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    def prev_frame(self) -> FrameData:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    def next_frame(self) -> FrameData:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    def seek(self, index: int) -> FrameData:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )

    def summary(self) -> Dict[str, Any]:
        raise NotImplementedError(
            "Live serial/USB/BLE streaming is out of scope for the v6 prototype"
        )


def _split_label(subject_id: int, *, is_upload: bool = False) -> str:
    if is_upload:
        return "UPLOAD"
    sid = int(subject_id)
    if sid in TRAIN_SIDS:
        return "TRAIN"
    if sid in VAL_SIDS:
        return "VAL"
    if sid in TEST_SIDS:
        return "TEST"
    return "OTHER"


def _check_excluded_filename(filename: str) -> None:
    base = Path(str(filename).replace("\\", "/")).name.lower()
    for token in _EXCLUDED_NAME_TOKENS:
        if token in base:
            raise UploadValidationError(
                "EXCLUDED_SCOPE",
                f"Dataset '{base}' is outside the v6 ring_g2a prototype scope (rejected token: {token}).",
                status_code=400,
            )


def _safe_stem(filename: str) -> str:
    raw_name = Path(str(filename).replace("\\", "/")).name
    stem = Path(raw_name).stem
    cleaned = _SAFE_NAME_RE.sub("_", stem).strip("_")
    return (cleaned[:48] or "upload").lower()


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
    raise UploadValidationError(
        "INVALID_CONTEXT",
        f"Field '{name}' must be a boolean.",
        status_code=400,
    )


def _parse_complex_scalar(value: Any, name: str) -> complex:
    if isinstance(value, (bool, np.bool_)):
        raise UploadValidationError(
            "INVALID_VALUE",
            f"Field '{name}' must not contain booleans.",
            status_code=400,
        )
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if not np.isfinite(f):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return complex(f, 0.0)
    if isinstance(value, (complex, np.complexfloating)):
        c = complex(value)
        if not (np.isfinite(c.real) and np.isfinite(c.imag)):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return c
    if isinstance(value, Mapping):
        re_val = value.get("real", value.get("re"))
        im_val = value.get("imag", value.get("im", 0.0))
        if re_val is None or isinstance(re_val, bool) or isinstance(im_val, bool):
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Complex object in '{name}' requires numeric 'real'/'re' (and optional 'imag'/'im').",
                status_code=400,
            )
        try:
            r = float(re_val)
            im = float(im_val)
        except (TypeError, ValueError) as exc:
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Complex object in '{name}' has non-numeric value.",
                status_code=400,
            ) from exc
        if not (np.isfinite(r) and np.isfinite(im)):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return complex(r, im)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        if isinstance(value[0], bool) or isinstance(value[1], bool):
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Field '{name}' must not contain booleans.",
                status_code=400,
            )
        try:
            r = float(value[0])
            im = float(value[1])
        except (TypeError, ValueError) as exc:
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Complex pair in '{name}' has non-numeric value.",
                status_code=400,
            ) from exc
        if not (np.isfinite(r) and np.isfinite(im)):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return complex(r, im)
    if isinstance(value, str):
        txt = value.strip().replace(" ", "").replace("i", "j")
        if not txt:
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Empty string in field '{name}'.",
                status_code=400,
            )
        try:
            c = complex(txt)
        except ValueError as exc:
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Could not parse complex value in '{name}'.",
                status_code=400,
            ) from exc
        if not (np.isfinite(c.real) and np.isfinite(c.imag)):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return c
    raise UploadValidationError(
        "INVALID_VALUE",
        f"Unsupported element type in '{name}'.",
        status_code=400,
    )


def _parse_complex_array(obj: Any, name: str, expected_m: int) -> np.ndarray:
    """Parse a 1D complex array of exact length `expected_m` with strict finiteness."""
    if obj is None:
        raise UploadValidationError(
            "MISSING_FIELD",
            f"Missing required voltage field '{name}'.",
            status_code=400,
        )
    if isinstance(obj, Mapping):
        re_list = obj.get("real", obj.get("re"))
        im_list = obj.get("imag", obj.get("im"))
        if not isinstance(re_list, (list, tuple)) or not isinstance(im_list, (list, tuple)):
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Field '{name}' object must contain 'real'/'re' and 'imag'/'im' lists.",
                status_code=400,
            )
        if len(re_list) != expected_m or len(im_list) != expected_m:
            raise UploadValidationError(
                "INVALID_SHAPE",
                f"Field '{name}' length must equal {expected_m} for the selected protocol.",
                status_code=400,
            )
        out = np.empty((expected_m,), dtype=np.complex128)
        for i in range(expected_m):
            if isinstance(re_list[i], bool) or isinstance(im_list[i], bool):
                raise UploadValidationError(
                    "INVALID_VALUE",
                    f"Field '{name}' must not contain booleans.",
                    status_code=400,
                )
            try:
                r = float(re_list[i])
                im = float(im_list[i])
            except (TypeError, ValueError) as exc:
                raise UploadValidationError(
                    "INVALID_VALUE",
                    f"Field '{name}' contains non-numeric entry at index {i}.",
                    status_code=400,
                ) from exc
            if not (np.isfinite(r) and np.isfinite(im)):
                raise UploadValidationError(
                    "NON_FINITE",
                    f"Field '{name}' contains NaN or Inf.",
                    status_code=400,
                )
            out[i] = complex(r, im)
        return out

    if not isinstance(obj, (list, tuple, np.ndarray)):
        raise UploadValidationError(
            "INVALID_VALUE",
            f"Field '{name}' must be an array of length {expected_m}.",
            status_code=400,
        )

    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("O", "b"):
            raise UploadValidationError(
                "INVALID_VALUE",
                f"Field '{name}' has unsupported dtype.",
                status_code=400,
            )
        if obj.ndim == 2 and obj.shape == (expected_m, 2):
            arr = obj.astype(np.float64)
            if not np.all(np.isfinite(arr)):
                raise UploadValidationError(
                    "NON_FINITE",
                    f"Field '{name}' contains NaN or Inf.",
                    status_code=400,
                )
            return arr[:, 0] + 1j * arr[:, 1]
        if obj.ndim != 1 or obj.shape[0] != expected_m:
            raise UploadValidationError(
                "INVALID_SHAPE",
                f"Field '{name}' length must equal {expected_m}, got shape {obj.shape}.",
                status_code=400,
            )
        arr_c = obj.astype(np.complex128)
        if not (np.all(np.isfinite(arr_c.real)) and np.all(np.isfinite(arr_c.imag))):
            raise UploadValidationError(
                "NON_FINITE",
                f"Field '{name}' contains NaN or Inf.",
                status_code=400,
            )
        return arr_c

    if len(obj) != expected_m:
        raise UploadValidationError(
            "INVALID_SHAPE",
            f"Field '{name}' length must equal {expected_m}, got {len(obj)}.",
            status_code=400,
        )
    out = np.array([_parse_complex_scalar(v, name) for v in obj], dtype=np.complex128)
    return out


def _infer_ring_pair(mode: str, sub_anatomy: str, filename: str) -> str:
    low_name = Path(str(filename).replace("\\", "/")).name.lower()
    low_sub = str(sub_anatomy).strip().lower()
    low_mode = str(mode).strip().lower()
    if low_mode == "breast":
        raise UploadValidationError(
            "EXCLUDED_SCOPE",
            "Breast planar datasets are excluded from the v6 ring_g2a prototype.",
            status_code=400,
        )
    if low_mode == "cranial":
        return "cranial_ring"
    if low_mode == "thorax":
        return "thorax_ring"
    if low_mode == "extremity":
        if low_sub == "calf":
            return "calf_ring"
        if low_sub == "thigh":
            return "thigh_ring"
        if low_sub == "forearm":
            return "forearm_ring"
    for pair in RING_PAIRS:
        if pair in low_name or pair.replace("_ring", "") in low_name:
            return pair
    raise UploadValidationError(
        "UNSUPPORTED_PAIR",
        "Could not map uploaded dataset to one of the 5 allowed ring_g2a anatomies.",
        status_code=400,
    )


def _scalar_str_safe(val: Any) -> str:
    arr = np.asarray(val)
    if arr.dtype.kind == "O":
        raise UploadValidationError(
            "PICKLE_FORBIDDEN",
            "Object dtype fields requiring pickle are rejected.",
            status_code=400,
        )
    if arr.ndim == 0:
        return str(arr.item())
    return str(arr.flat[0])


def _validate_size(raw_bytes: bytes) -> None:
    if len(raw_bytes) == 0:
        raise UploadValidationError("EMPTY_UPLOAD", "Uploaded file is empty.", status_code=400)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise UploadValidationError(
            "UPLOAD_TOO_LARGE",
            f"Uploaded file exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            status_code=413,
        )


def validate_and_parse_npz_upload(raw_bytes: bytes, filename: str) -> Tuple[Gate0Dataset, str]:
    """Validate an uploaded `.npz` archive strictly with `allow_pickle=False`."""
    _validate_size(raw_bytes)
    _check_excluded_filename(filename)

    try:
        raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except ValueError as exc:
        msg = str(exc)
        code = "PICKLE_FORBIDDEN" if "pickle" in msg.lower() else "INVALID_NPZ"
        raise UploadValidationError(
            code,
            "Uploaded .npz requires pickle or is malformed (allow_pickle=False enforced).",
            status_code=400,
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise UploadValidationError(
            "INVALID_NPZ",
            f"Could not read .npz archive safely ({exc.__class__.__name__}).",
            status_code=400,
        ) from exc

    with raw:
        data: Dict[str, np.ndarray] = {}
        for key in raw.files:
            try:
                arr = raw[key]
            except ValueError as exc:
                raise UploadValidationError(
                    "PICKLE_FORBIDDEN",
                    f"Field '{key}' requires pickle deserialization and was rejected.",
                    status_code=400,
                ) from exc
            if arr.dtype.kind == "O":
                raise UploadValidationError(
                    "PICKLE_FORBIDDEN",
                    f"Field '{key}' uses object dtype (rejected for safety).",
                    status_code=400,
                )
            data[key] = arr

    required = (
        "V_10k",
        "V_100k",
        "V_ref_10k",
        "V_ref_100k",
        "label_bin",
        "sector8",
        "lesion_xyz_r",
        "mask_3d",
        "anatomy_slice",
        "meta_shift",
        "subject_id",
        "mode",
        "protocol",
    )
    missing = [k for k in required if k not in data]
    if missing:
        raise UploadValidationError(
            "MISSING_FIELD",
            f"Uploaded .npz is missing required Gate0Dataset fields: {missing}.",
            status_code=400,
        )

    sensor_type = _scalar_str_safe(data["sensor_type"]) if "sensor_type" in data else SENSOR_TYPE_RING
    if sensor_type != SENSOR_TYPE_RING:
        raise UploadValidationError(
            "EXCLUDED_SCOPE",
            f"sensor_type '{sensor_type}' is excluded; only '{SENSOR_TYPE_RING}' is accepted.",
            status_code=400,
        )

    protocol = _scalar_str_safe(data["protocol"])
    if protocol not in PROTOCOLS:
        raise UploadValidationError(
            "UNSUPPORTED_PROTOCOL",
            f"Unsupported protocol '{protocol}'; expected one of {PROTOCOLS}.",
            status_code=400,
        )

    v10 = np.asarray(data["V_10k"])
    if v10.ndim != 2:
        raise UploadValidationError(
            "INVALID_SHAPE",
            f"V_10k must be 2D (N, M), got shape {v10.shape}.",
            status_code=400,
        )
    m_ch = int(v10.shape[1])
    if m_ch not in ALLOWED_CHANNEL_COUNTS or m_ch != PROTOCOL_CHANNELS[protocol]:
        raise UploadValidationError(
            "INVALID_SHAPE",
            f"Channel count M={m_ch} does not match protocol '{protocol}' (expected {PROTOCOL_CHANNELS[protocol]}).",
            status_code=400,
        )

    v_ref10 = np.asarray(data["V_ref_10k"], dtype=np.complex128)
    v_ref100 = np.asarray(data["V_ref_100k"], dtype=np.complex128)
    if v_ref10.ndim == 1:
        v_ref10 = v_ref10[None, :]
    if v_ref100.ndim == 1:
        v_ref100 = v_ref100[None, :]

    mode = _scalar_str_safe(data["mode"])
    sub_anatomy = _scalar_str_safe(data["sub_anatomy"]) if "sub_anatomy" in data else ""
    pair = _infer_ring_pair(mode, sub_anatomy, filename)

    try:
        ds = Gate0Dataset(
            V_10k=np.asarray(data["V_10k"], dtype=np.complex128),
            V_100k=np.asarray(data["V_100k"], dtype=np.complex128),
            V_ref_10k=v_ref10,
            V_ref_100k=v_ref100,
            label_bin=np.asarray(data["label_bin"], dtype=np.int64).reshape(-1),
            sector8=np.asarray(data["sector8"], dtype=np.int64).reshape(-1),
            lesion_xyz_r=np.asarray(data["lesion_xyz_r"], dtype=np.float64),
            mask_3d=np.asarray(data["mask_3d"], dtype=np.uint8),
            anatomy_slice=np.asarray(data["anatomy_slice"], dtype=np.uint8),
            meta_shift=np.asarray(data["meta_shift"], dtype=np.float64),
            subject_id=np.asarray(data["subject_id"], dtype=np.int64).reshape(-1),
            mode=mode,
            protocol=protocol,
            provenance=_scalar_str_safe(data["provenance"]) if "provenance" in data else "UPLOAD",
            sensor_type=sensor_type,
            sub_anatomy=sub_anatomy,
            label_2cls=(
                np.asarray(data["label_2cls"], dtype=np.int64).reshape(-1)
                if "label_2cls" in data
                else None
            ),
        )
        validate_gate0_dataset(ds)
    except UploadValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise UploadValidationError(
            "INVALID_DATASET",
            f"Gate0Dataset validation failed: {exc}",
            status_code=400,
        ) from exc

    return ds, pair


def validate_single_frame_mapping(
    payload: Mapping[str, Any],
    *,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate a single-frame JSON/inline mapping with explicit context fields."""
    if not isinstance(payload, Mapping):
        raise UploadValidationError(
            "INVALID_JSON",
            "Single-frame payload must be a JSON object.",
            status_code=400,
        )
    ovr = dict(overrides) if overrides else {}

    protocol = ovr.get("protocol", payload.get("protocol"))
    anatomy = ovr.get("anatomy", payload.get("anatomy", payload.get("pair")))
    if not isinstance(protocol, str) or protocol not in PROTOCOLS:
        raise UploadValidationError(
            "MISSING_CONTEXT",
            f"Explicit 'protocol' is required and must be one of {PROTOCOLS}.",
            status_code=400,
        )
    if not isinstance(anatomy, str) or anatomy not in RING_PAIRS:
        raise UploadValidationError(
            "MISSING_CONTEXT",
            f"Explicit 'anatomy' is required and must be one of {RING_PAIRS}.",
            status_code=400,
        )

    sensor_type = ovr.get("sensor_type", payload.get("sensor_type", SENSOR_TYPE_RING))
    if sensor_type != SENSOR_TYPE_RING:
        raise UploadValidationError(
            "EXCLUDED_SCOPE",
            f"sensor_type '{sensor_type}' is excluded; only '{SENSOR_TYPE_RING}' is accepted.",
            status_code=400,
        )

    expected_m = PROTOCOL_CHANNELS[protocol]
    v10 = _parse_complex_array(payload.get("V_10k"), "V_10k", expected_m)
    v100 = _parse_complex_array(payload.get("V_100k"), "V_100k", expected_m)
    vr10 = _parse_complex_array(payload.get("V_ref_10k"), "V_ref_10k", expected_m)
    vr100 = _parse_complex_array(payload.get("V_ref_100k"), "V_ref_100k", expected_m)

    raw_rel = ovr.get("input_rel_order", payload.get("input_rel_order", False))
    input_rel_order = _parse_bool(raw_rel, "input_rel_order")
    raw_fault = ovr.get("contact_fault", payload.get("contact_fault", False))
    contact_fault = _parse_bool(raw_fault, "contact_fault")

    raw_sid = payload.get("subject_id", 0)
    if isinstance(raw_sid, bool):
        raise UploadValidationError("INVALID_CONTEXT", "subject_id must be an integer.")
    try:
        subject_id = int(raw_sid)
    except (TypeError, ValueError) as exc:
        raise UploadValidationError("INVALID_CONTEXT", "subject_id must be an integer.") from exc

    return {
        "anatomy": anatomy,
        "protocol": protocol,
        "sensor_type": sensor_type,
        "subject_id": subject_id,
        "input_rel_order": input_rel_order,
        "contact_fault": contact_fault,
        "V_10k": v10,
        "V_100k": v100,
        "V_ref_10k": vr10,
        "V_ref_100k": vr100,
    }


def _reject_json_constant(token: str) -> Any:
    raise UploadValidationError(
        "NON_FINITE",
        f"JSON contains non-finite constant '{token}'.",
        status_code=400,
    )


def validate_and_parse_json_upload(
    raw_bytes: bytes,
    filename: str,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse and strictly validate a single-frame `.json` upload."""
    _validate_size(raw_bytes)
    _check_excluded_filename(filename)
    try:
        text = raw_bytes.decode("utf-8")
        obj = json.loads(text, parse_constant=_reject_json_constant)
    except UploadValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadValidationError(
            "INVALID_JSON",
            f"Could not parse JSON upload: {exc}",
            status_code=400,
        ) from exc
    return validate_single_frame_mapping(obj, overrides=overrides)


def validate_and_parse_csv_upload(
    raw_bytes: bytes,
    filename: str,
    *,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Parse and strictly validate a single-frame `.csv` upload.

    Context keys (`protocol`, `anatomy`, optional `input_rel_order`,
    `contact_fault`, `sensor_type`) may be supplied via `# key=value` header
    comments and/or form `overrides`.

    Supported column schemas (`M` rows, `96` or `192`):
    - Split real/imag: `V_10k_re`, `V_10k_im`, `V_100k_re`, `V_100k_im`,
      `V_ref_10k_re`, `V_ref_10k_im`, `V_ref_100k_re`, `V_ref_100k_im`
      (aliases `_real`/`_imag` also accepted).
    - Complex/real: `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k`.
    """
    _validate_size(raw_bytes)
    _check_excluded_filename(filename)
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadValidationError(
            "INVALID_CSV",
            "CSV upload must be UTF-8 encoded.",
            status_code=400,
        ) from exc

    context: Dict[str, Any] = {}
    data_lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            m = _CONTEXT_COMMENT_RE.match(stripped)
            if m:
                context[m.group(1).strip().lower()] = m.group(2).strip()
            continue
        data_lines.append(line)

    if overrides:
        for k, v in overrides.items():
            if v is not None and str(v).strip() != "":
                context[k.strip().lower()] = v

    if not data_lines:
        raise UploadValidationError("INVALID_CSV", "CSV upload contains no data rows.", status_code=400)

    reader = csv.DictReader(io.StringIO("\n".join(data_lines)))
    if not reader.fieldnames:
        raise UploadValidationError("INVALID_CSV", "CSV upload is missing a header row.", status_code=400)

    header_map = {h.strip().lower(): h for h in reader.fieldnames if h is not None}
    rows = [r for r in reader if any((val or "").strip() for val in r.values())]

    def _find_col(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand.lower() in header_map:
                return header_map[cand.lower()]
        return None

    base_names = ("V_10k", "V_100k", "V_ref_10k", "V_ref_100k")
    split_cols: Dict[str, Tuple[str, str]] = {}
    has_all_split = True
    for name in base_names:
        c_re = _find_col(f"{name}_re", f"{name}_real")
        c_im = _find_col(f"{name}_im", f"{name}_imag")
        if c_re is not None and c_im is not None:
            split_cols[name] = (c_re, c_im)
        else:
            has_all_split = False

    payload: Dict[str, Any] = {
        "protocol": context.get("protocol"),
        "anatomy": context.get("anatomy", context.get("pair")),
        "sensor_type": context.get("sensor_type", SENSOR_TYPE_RING),
        "input_rel_order": context.get("input_rel_order", False),
        "contact_fault": context.get("contact_fault", False),
        "subject_id": context.get("subject_id", 0),
    }

    if has_all_split:
        for name in base_names:
            c_re, c_im = split_cols[name]
            payload[name] = {
                "real": [_parse_complex_scalar(r[c_re], c_re).real for r in rows],
                "imag": [_parse_complex_scalar(r[c_im], c_im).real for r in rows],
            }
    else:
        direct_cols: Dict[str, str] = {}
        missing_cols: List[str] = []
        for name in base_names:
            col = _find_col(name)
            if col is None:
                missing_cols.append(name)
            else:
                direct_cols[name] = col
        if missing_cols:
            raise UploadValidationError(
                "MISSING_FIELD",
                f"CSV upload is missing required columns: {missing_cols} (or matching *_re/*_im columns).",
                status_code=400,
            )
        for name in base_names:
            col = direct_cols[name]
            payload[name] = [r[col] for r in rows]

    return validate_single_frame_mapping(payload)


class FileReplaySource(FrameSource):
    """Read-only replay source backed by a `Gate0Dataset` or validated single frame."""

    def __init__(
        self,
        *,
        source_id: str,
        anatomy: str,
        protocol: str,
        sensor_type: str = SENSOR_TYPE_RING,
        dataset: Optional[Gate0Dataset] = None,
        single_frame: Optional[Mapping[str, Any]] = None,
        split_filter: str = "test",
        is_upload: bool = False,
        input_rel_order: bool = False,
        display_name: Optional[str] = None,
    ) -> None:
        if (dataset is None) == (single_frame is None):
            raise ValueError("Specify exactly one of 'dataset' or 'single_frame'")
        if anatomy not in RING_PAIRS:
            raise ValueError(f"Unsupported anatomy {anatomy!r}")
        if protocol not in PROTOCOLS:
            raise ValueError(f"Unsupported protocol {protocol!r}")
        if sensor_type != SENSOR_TYPE_RING:
            raise ValueError(f"Unsupported sensor_type {sensor_type!r}")
        if split_filter not in ALLOWED_SPLIT_FILTERS:
            raise ValueError(f"Unsupported split_filter {split_filter!r}")

        self._source_id = source_id
        self._anatomy = anatomy
        self._protocol = protocol
        self._sensor_type = sensor_type
        self._dataset = dataset
        self._single_frame = dict(single_frame) if single_frame is not None else None
        self._is_upload = bool(is_upload)
        self._input_rel_order = bool(input_rel_order)
        self._display_name = display_name or source_id
        self._split_filter = split_filter
        self._indices: np.ndarray = np.array([0], dtype=np.int64)
        self._cursor: int = 0
        self._apply_split_filter(split_filter)

    @classmethod
    def from_repo(
        cls,
        pair: str,
        protocol: str,
        *,
        split_filter: str = "test",
        data_dir: Optional[Path] = None,
    ) -> "FileReplaySource":
        """Open one of the 10 bundled `ring_g2a` datasets read-only (`allow_pickle=False`)."""
        if (pair, protocol) not in ALLOWED_RUNS:
            raise ValueError(f"Unsupported repo run {pair}:{protocol}")
        base_dir = data_dir if data_dir is not None else (REPO_ROOT / GATE0_DATA_REL)
        path = base_dir / dataset_filename(pair, protocol)
        ds = load_gate0_dataset(path)
        if ds.sensor_type != SENSOR_TYPE_RING:
            raise ValueError(f"Expected sensor_type '{SENSOR_TYPE_RING}', got '{ds.sensor_type}'")
        return cls(
            source_id=f"{pair}:{protocol}",
            anatomy=pair,
            protocol=protocol,
            sensor_type=ds.sensor_type,
            dataset=ds,
            split_filter=split_filter,
            is_upload=False,
            input_rel_order=False,
            display_name=f"{pair} ({protocol})",
        )

    @classmethod
    def from_dataset(
        cls,
        source_id: str,
        dataset: Gate0Dataset,
        anatomy: str,
        *,
        split_filter: str = "all",
        is_upload: bool = True,
        input_rel_order: bool = False,
        display_name: Optional[str] = None,
    ) -> "FileReplaySource":
        """Wrap an already-validated uploaded `Gate0Dataset`."""
        return cls(
            source_id=source_id,
            anatomy=anatomy,
            protocol=dataset.protocol,
            sensor_type=dataset.sensor_type,
            dataset=dataset,
            split_filter=split_filter,
            is_upload=is_upload,
            input_rel_order=input_rel_order,
            display_name=display_name or source_id,
        )

    @classmethod
    def from_single_frame(
        cls,
        source_id: str,
        frame: Mapping[str, Any],
        *,
        display_name: Optional[str] = None,
    ) -> "FileReplaySource":
        """Wrap a validated single-frame `.csv` or `.json` upload."""
        return cls(
            source_id=source_id,
            anatomy=str(frame["anatomy"]),
            protocol=str(frame["protocol"]),
            sensor_type=str(frame.get("sensor_type", SENSOR_TYPE_RING)),
            single_frame=frame,
            split_filter="all",
            is_upload=True,
            input_rel_order=bool(frame.get("input_rel_order", False)),
            display_name=display_name or source_id,
        )

    def _apply_split_filter(self, split_filter: str) -> None:
        if split_filter not in ALLOWED_SPLIT_FILTERS:
            raise ValueError(
                f"Unsupported split_filter '{split_filter}'; expected one of {ALLOWED_SPLIT_FILTERS}"
            )
        if self._dataset is None:
            self._split_filter = "all"
            self._indices = np.array([0], dtype=np.int64)
            self._cursor = 0
            return

        sids = np.asarray(self._dataset.subject_id, dtype=np.int64)
        if split_filter == "all":
            idx = np.arange(sids.shape[0], dtype=np.int64)
        elif split_filter == "test":
            idx = np.flatnonzero(np.isin(sids, TEST_SIDS))
        elif split_filter == "val":
            idx = np.flatnonzero(np.isin(sids, VAL_SIDS))
        else:
            idx = np.flatnonzero(np.isin(sids, TRAIN_SIDS))

        if idx.size == 0:
            raise ValueError(f"No frames match split_filter='{split_filter}' in '{self._source_id}'")

        self._split_filter = split_filter
        self._indices = idx
        self._cursor = 0

    def set_split_filter(self, split_filter: str) -> None:
        """Change the active split view (`test` / `all` / `train` / `val`) and reset cursor."""
        self._apply_split_filter(split_filter)

    @property
    def source_id(self) -> str:
        return self._source_id

    @property
    def anatomy(self) -> str:
        return self._anatomy

    @property
    def protocol(self) -> str:
        return self._protocol

    @property
    def sensor_type(self) -> str:
        return self._sensor_type

    @property
    def split_filter(self) -> str:
        return self._split_filter

    @property
    def frame_count(self) -> int:
        return int(self._indices.shape[0])

    @property
    def frame_index(self) -> int:
        return int(self._cursor)

    def _build_frame(self, idx: int) -> FrameData:
        if idx < 0 or idx >= self.frame_count:
            raise IndexError(f"frame_index {idx} out of range [0, {self.frame_count - 1}]")
        if self._single_frame is not None:
            sf = self._single_frame
            sid = int(sf.get("subject_id", 0))
            return FrameData(
                source_id=self._source_id,
                frame_index=0,
                frame_count=1,
                raw_index=0,
                anatomy=self._anatomy,
                protocol=self._protocol,
                sensor_type=self._sensor_type,
                subject_id=sid,
                split="UPLOAD",
                contact_fault=bool(sf.get("contact_fault", False)),
                input_rel_order=bool(sf.get("input_rel_order", False)),
                V_10k=np.asarray(sf["V_10k"], dtype=np.complex128).copy(),
                V_100k=np.asarray(sf["V_100k"], dtype=np.complex128).copy(),
                V_ref_10k=np.asarray(sf["V_ref_10k"], dtype=np.complex128).copy(),
                V_ref_100k=np.asarray(sf["V_ref_100k"], dtype=np.complex128).copy(),
                ground_truth={},
            )

        assert self._dataset is not None
        ds = self._dataset
        raw_idx = int(self._indices[idx])
        sid = int(ds.subject_id[raw_idx])
        lbl_bin = int(ds.label_bin[raw_idx])
        sec8 = int(ds.sector8[raw_idx])
        gt: Dict[str, Any] = {
            "label_bin": lbl_bin,
            "sector8": sec8,
            "display_sector": (sec8 + 1) if sec8 >= 0 else None,
        }
        if ds.label_2cls is not None:
            gt["label_2cls"] = int(ds.label_2cls[raw_idx])
        return FrameData(
            source_id=self._source_id,
            frame_index=idx,
            frame_count=self.frame_count,
            raw_index=raw_idx,
            anatomy=self._anatomy,
            protocol=self._protocol,
            sensor_type=self._sensor_type,
            subject_id=sid,
            split=_split_label(sid, is_upload=self._is_upload),
            contact_fault=False,
            input_rel_order=self._input_rel_order,
            V_10k=np.asarray(ds.V_10k[raw_idx], dtype=np.complex128).copy(),
            V_100k=np.asarray(ds.V_100k[raw_idx], dtype=np.complex128).copy(),
            V_ref_10k=np.asarray(ds.V_ref_10k[sid], dtype=np.complex128).copy(),
            V_ref_100k=np.asarray(ds.V_ref_100k[sid], dtype=np.complex128).copy(),
            ground_truth=gt,
        )

    def get_frame(self, index: Optional[int] = None) -> FrameData:
        target = self._cursor if index is None else int(index)
        return self._build_frame(target)

    def prev_frame(self) -> FrameData:
        self._cursor = max(0, self._cursor - 1)
        return self._build_frame(self._cursor)

    def next_frame(self) -> FrameData:
        self._cursor = min(self.frame_count - 1, self._cursor + 1)
        return self._build_frame(self._cursor)

    def seek(self, index: int) -> FrameData:
        idx = int(index)
        if idx < 0 or idx >= self.frame_count:
            raise IndexError(f"frame_index {idx} out of range [0, {self.frame_count - 1}]")
        self._cursor = idx
        return self._build_frame(idx)

    def summary(self) -> Dict[str, Any]:
        subject_counts: Dict[str, int] = {}
        split_options: List[str] = ["all"]
        total_raw_frames = self.frame_count
        if self._dataset is not None:
            sids = np.asarray(self._dataset.subject_id, dtype=np.int64)
            total_raw_frames = int(sids.shape[0])
            u, c = np.unique(sids, return_counts=True)
            subject_counts = {str(int(k)): int(v) for k, v in zip(u, c)}
            split_options = ["all"]
            if np.any(np.isin(sids, TRAIN_SIDS)):
                split_options.append("train")
            if np.any(np.isin(sids, VAL_SIDS)):
                split_options.append("val")
            if np.any(np.isin(sids, TEST_SIDS)):
                split_options.append("test")

        return {
            "id": self._source_id,
            "display_name": self._display_name,
            "kind": "upload" if self._is_upload else "repo",
            "pair": self._anatomy,
            "anatomy": self._anatomy,
            "ta2_label": TA2_LABELS.get(self._anatomy, "UNKNOWN"),
            "protocol": self._protocol,
            "sensor_type": self._sensor_type,
            "channels": PROTOCOL_CHANNELS[self._protocol],
            "split_filter": self._split_filter,
            "split_options": split_options,
            "frame_count": self.frame_count,
            "total_frames": total_raw_frames,
            "frame_index": self._cursor,
            "subject_counts": subject_counts,
            "input_rel_order": self._input_rel_order,
        }


class SourceRegistry:
    """In-memory registry for the 10 repo `ring_g2a` sources plus validated uploads."""

    def __init__(
        self,
        *,
        data_dir: Optional[Path] = None,
        upload_dir: Optional[Path] = None,
        default_source_id: str = "thigh_ring:skip5_d6",
    ) -> None:
        self._data_dir = data_dir if data_dir is not None else (REPO_ROOT / GATE0_DATA_REL)
        self._upload_dir = (
            upload_dir
            if upload_dir is not None
            else (REPO_ROOT / DEFAULT_CACHE_REL / UPLOAD_SUBDIR)
        )
        self._sources: Dict[str, FileReplaySource] = {}
        self._upload_order: List[str] = []
        self._upload_seq: int = 0
        self.active_source_id: str = (
            default_source_id if default_source_id in {f"{p}:{pr}" for p, pr in ALLOWED_RUNS} else "thigh_ring:skip5_d6"
        )
        self.active_split_filter: str = "test"

    def _is_repo_source_id(self, source_id: str) -> Optional[Tuple[str, str]]:
        for pair, protocol in ALLOWED_RUNS:
            if source_id == f"{pair}:{protocol}":
                return pair, protocol
        return None

    def get_source(self, source_id: str) -> FileReplaySource:
        if source_id in self._sources:
            return self._sources[source_id]
        repo_spec = self._is_repo_source_id(source_id)
        if repo_spec is None:
            raise KeyError(f"Unknown source_id '{source_id}'")
        pair, protocol = repo_spec
        src = FileReplaySource.from_repo(
            pair,
            protocol,
            split_filter="test",
            data_dir=self._data_dir,
        )
        self._sources[source_id] = src
        return src

    def select(self, source_id: str, *, split_filter: Optional[str] = None) -> Dict[str, Any]:
        src = self.get_source(source_id)
        if split_filter is not None:
            if split_filter not in ALLOWED_SPLIT_FILTERS:
                raise ValueError(
                    f"Unsupported split_filter '{split_filter}'; expected one of {ALLOWED_SPLIT_FILTERS}"
                )
            src.set_split_filter(split_filter)
        self.active_source_id = src.source_id
        self.active_split_filter = src.split_filter
        return src.summary()

    def _prune_uploads(self) -> None:
        while len(self._upload_order) > MAX_UPLOAD_FILES:
            oldest_id = self._upload_order.pop(0)
            self._sources.pop(oldest_id, None)
            safe_file = self._upload_dir / f"{oldest_id.replace(':', '_')}.npz"
            if safe_file.is_file():
                try:
                    safe_file.unlink()
                except OSError:
                    pass

    def register_upload(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        overrides: Optional[Mapping[str, Any]] = None,
        persist_npz: bool = True,
    ) -> Dict[str, Any]:
        """Validate `.npz`, `.csv`, or `.json` upload and register as active source."""
        _validate_size(raw_bytes)
        _check_excluded_filename(filename)

        ext = Path(str(filename).replace("\\", "/")).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            raise UploadValidationError(
                "UNSUPPORTED_FORMAT",
                f"Unsupported upload extension '{ext or '(none)'}'; allowed: {ALLOWED_UPLOAD_EXTENSIONS}.",
                status_code=400,
            )

        self._upload_seq += 1
        stem = _safe_stem(filename)
        upload_id = f"upload:{self._upload_seq:03d}_{stem}"
        display_name = f"Upload: {stem}{ext}"

        if ext == ".npz":
            ds, pair = validate_and_parse_npz_upload(raw_bytes, filename)
            if persist_npz:
                self._upload_dir.mkdir(parents=True, exist_ok=True)
                target = (self._upload_dir / f"{upload_id.replace(':', '_')}.npz").resolve()
                if target.parent != self._upload_dir.resolve():
                    raise UploadValidationError(
                        "INVALID_FILENAME",
                        "Upload filename failed containment check.",
                        status_code=400,
                    )
                target.write_bytes(raw_bytes)
            src = FileReplaySource.from_dataset(
                upload_id,
                ds,
                pair,
                split_filter="all",
                is_upload=True,
                input_rel_order=False,
                display_name=display_name,
            )
        elif ext == ".json":
            frame = validate_and_parse_json_upload(raw_bytes, filename, overrides=overrides)
            src = FileReplaySource.from_single_frame(upload_id, frame, display_name=display_name)
        else:
            frame = validate_and_parse_csv_upload(raw_bytes, filename, overrides=overrides)
            src = FileReplaySource.from_single_frame(upload_id, frame, display_name=display_name)

        self._sources[upload_id] = src
        self._upload_order.append(upload_id)
        self._prune_uploads()
        self.active_source_id = upload_id
        self.active_split_filter = src.split_filter
        return src.summary()

    def resolve_frame(
        self,
        source_id: Optional[str] = None,
        frame_index: Optional[int] = None,
        *,
        split_filter: Optional[str] = None,
    ) -> FrameData:
        target_id = source_id if source_id else self.active_source_id
        src = self.get_source(target_id)
        if split_filter is not None and split_filter != src.split_filter:
            src.set_split_filter(split_filter)
        if frame_index is not None:
            return src.seek(int(frame_index))
        return src.get_frame()

    def list_sources(
        self,
        cache_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """List all 10 bundled `ring_g2a` sources + uploaded sources (no local paths)."""
        cache_map = {str(r["id"]): dict(r) for r in (cache_rows or ())}
        items: List[Dict[str, Any]] = []
        for pair, protocol in ALLOWED_RUNS:
            sid = f"{pair}:{protocol}"
            cache_info = cache_map.get(sid, {})
            loaded = self._sources.get(sid)
            if loaded is not None:
                entry = loaded.summary()
            else:
                entry = {
                    "id": sid,
                    "display_name": f"{pair} ({protocol})",
                    "kind": "repo",
                    "pair": pair,
                    "anatomy": pair,
                    "ta2_label": TA2_LABELS[pair],
                    "protocol": protocol,
                    "sensor_type": SENSOR_TYPE_RING,
                    "channels": PROTOCOL_CHANNELS[protocol],
                    "split_filter": "test",
                    "split_options": ["all", "train", "val", "test"],
                    "frame_count": None,
                    "total_frames": None,
                    "frame_index": 0,
                    "subject_counts": {},
                    "input_rel_order": False,
                }
            entry["cache_status"] = cache_info.get("status", "unknown")
            entry["cache_error"] = cache_info.get("error_code")
            entry["th_val"] = cache_info.get("th_val")
            entry["th_binding_source"] = cache_info.get("th_binding_source")
            entry["default_split"] = "test"
            items.append(entry)

        for uid in self._upload_order:
            src = self._sources.get(uid)
            if src is None:
                continue
            cache_info = cache_map.get(f"{src.anatomy}:{src.protocol}", {})
            entry = src.summary()
            entry["cache_status"] = cache_info.get("status", "unknown")
            entry["cache_error"] = cache_info.get("error_code")
            entry["th_val"] = cache_info.get("th_val")
            entry["th_binding_source"] = cache_info.get("th_binding_source")
            entry["default_split"] = "all"
            items.append(entry)

        return {
            "active_source_id": self.active_source_id,
            "active_split_filter": self.active_split_filter,
            "sources": items,
        }
