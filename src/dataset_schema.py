"""Standardized Gate 0 dataset schema loader, saver, and anti-leakage validator.

Every in-silico dataset (from MATLAB/Octave EIDORS `.mat` or the local Python 3D
FVM-CEM generator `.npz`) uses this exact schema so all 3 AI layers consume one
format with zero rework:
  - Lapis 1 (Robustness): `V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k`, `meta_shift`
  - Lapis 2 (TinyML MCU): `label_bin`, `sector8`, `subject_id`, `mode`, `protocol`
  - Lapis 3 (Deep Learning): `mask_3d`, `anatomy_slice`, `lesion_xyz_r`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio

SUPPORTED_MODES: Tuple[str, ...] = ("cranial", "extremity", "thorax", "breast")
SUPPORTED_PROTOCOLS: Tuple[str, ...] = ("opp_unique_d8", "skip5_d6")

REQUIRED_FIELDS: Tuple[str, ...] = (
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


@dataclass
class Gate0Dataset:
    """In-memory container for a validated Gate 0 multi-area fdEIT dataset."""

    V_10k: np.ndarray          # (N, M) complex128
    V_100k: np.ndarray         # (N, M) complex128
    V_ref_10k: np.ndarray      # (S, M) complex128
    V_ref_100k: np.ndarray     # (S, M) complex128
    label_bin: np.ndarray      # (N,) int64 in {0, 1}
    sector8: np.ndarray        # (N,) int64 in {-1, 0..7}
    lesion_xyz_r: np.ndarray   # (N, 4) float64 [x_mm, y_mm, z_mm, r_mm]
    mask_3d: np.ndarray        # (N, H, W) uint8 in {0, 1}
    anatomy_slice: np.ndarray  # (H, W) uint8 tissue labels
    meta_shift: np.ndarray     # (N, 3) float64 [d_theta_deg, d_z_mm, zl_scale]
    subject_id: np.ndarray     # (N,) int64
    mode: str
    protocol: str
    anatomy_image: Optional[np.ndarray] = None  # optional (H_img, W_img) float32 CT/MRI bg
    extent_mm: Optional[np.ndarray] = None      # optional (4,) [xmin, xmax, ymin, ymax]
    provenance: str = "UNSPECIFIED"
    sensor_type: str = "ring_g2a"               # "ring_g2a" | "ring_1r" | "planar_4x4"
    el_xyz_mm: Optional[np.ndarray] = None      # optional (16, 3) float64 electrode centers
    label_2cls: Optional[np.ndarray] = None     # optional (N,) int64 (-1 norm, 0 res, 1 cond)
    pathology_id: Optional[np.ndarray] = None   # optional (N,) int64 specific pathology code
    sub_anatomy: str = ""                       # optional ("calf" | "thigh" | "forearm")

    @property
    def n_samples(self) -> int:
        return int(self.V_10k.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.V_10k.shape[1])


def validate_gate0_dataset(ds: Gate0Dataset) -> None:
    """Strictly validate Gate 0 shapes, dtypes, finiteness, and Anti-Slip invariants."""
    if ds.mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {ds.mode!r}; expected one of {SUPPORTED_MODES}")
    if ds.protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(
            f"Unsupported protocol {ds.protocol!r}; expected one of {SUPPORTED_PROTOCOLS}"
        )

    N, M = ds.V_10k.shape
    if N < 1 or M < 1:
        raise ValueError(f"Empty voltage array: shape={(N, M)}")
    if ds.V_100k.shape != (N, M):
        raise ValueError(f"V_100k shape {ds.V_100k.shape} != V_10k shape {(N, M)}")
    if ds.V_ref_10k.ndim != 2 or ds.V_ref_10k.shape[1] != M:
        raise ValueError(f"V_ref_10k shape {ds.V_ref_10k.shape} incompatible with M={M}")
    if ds.V_ref_100k.shape != ds.V_ref_10k.shape:
        raise ValueError(f"V_ref_100k shape {ds.V_ref_100k.shape} != V_ref_10k {ds.V_ref_10k.shape}")

    for name, arr in (
        ("V_10k", ds.V_10k),
        ("V_100k", ds.V_100k),
        ("V_ref_10k", ds.V_ref_10k),
        ("V_ref_100k", ds.V_ref_100k),
        ("lesion_xyz_r", ds.lesion_xyz_r),
        ("meta_shift", ds.meta_shift),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Field {name} contains NaN or Inf")

    if ds.label_bin.shape != (N,):
        raise ValueError(f"label_bin shape {ds.label_bin.shape} != ({N},)")
    if not np.all(np.isin(ds.label_bin, (0, 1))):
        raise ValueError("label_bin must contain only 0 and 1")

    if ds.sector8.shape != (N,):
        raise ValueError(f"sector8 shape {ds.sector8.shape} != ({N},)")
    pos = ds.label_bin == 1
    if np.any(pos) and not np.all((ds.sector8[pos] >= 0) & (ds.sector8[pos] <= 7)):
        raise ValueError("Positive samples must have sector8 in 0..7")

    if ds.lesion_xyz_r.shape != (N, 4):
        raise ValueError(f"lesion_xyz_r shape {ds.lesion_xyz_r.shape} != ({N}, 4)")
    if ds.meta_shift.shape != (N, 3):
        raise ValueError(f"meta_shift shape {ds.meta_shift.shape} != ({N}, 3)")
    if ds.subject_id.shape != (N,):
        raise ValueError(f"subject_id shape {ds.subject_id.shape} != ({N},)")

    # Anti-Slip Rule #1: mask_3d & anatomy_slice must be present and aligned
    if ds.mask_3d.ndim != 3 or ds.mask_3d.shape[0] != N:
        raise ValueError(f"mask_3d must have shape (N, H, W), got {ds.mask_3d.shape}")
    if ds.anatomy_slice.shape != ds.mask_3d.shape[1:]:
        raise ValueError(
            f"anatomy_slice shape {ds.anatomy_slice.shape} != mask_3d spatial {ds.mask_3d.shape[1:]}"
        )

    n_subj = ds.V_ref_10k.shape[0]
    if np.any(ds.subject_id < 0) or np.any(ds.subject_id >= n_subj):
        raise ValueError(f"subject_id values must index V_ref_10k [0, {n_subj - 1}]")


def save_gate0_npz(path: str | Path, ds: Gate0Dataset) -> Path:
    """Validate and save a Gate0Dataset to a compressed `.npz` archive."""
    validate_gate0_dataset(ds)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "V_10k": np.asarray(ds.V_10k, dtype=np.complex128),
        "V_100k": np.asarray(ds.V_100k, dtype=np.complex128),
        "V_ref_10k": np.asarray(ds.V_ref_10k, dtype=np.complex128),
        "V_ref_100k": np.asarray(ds.V_ref_100k, dtype=np.complex128),
        "label_bin": np.asarray(ds.label_bin, dtype=np.int64),
        "sector8": np.asarray(ds.sector8, dtype=np.int64),
        "lesion_xyz_r": np.asarray(ds.lesion_xyz_r, dtype=np.float64),
        "mask_3d": np.asarray(ds.mask_3d, dtype=np.uint8),
        "anatomy_slice": np.asarray(ds.anatomy_slice, dtype=np.uint8),
        "meta_shift": np.asarray(ds.meta_shift, dtype=np.float64),
        "subject_id": np.asarray(ds.subject_id, dtype=np.int64),
        "mode": np.array(ds.mode),
        "protocol": np.array(ds.protocol),
        "provenance": np.array(ds.provenance),
    }
    if ds.anatomy_image is not None:
        payload["anatomy_image"] = np.asarray(ds.anatomy_image, dtype=np.float32)
    if ds.extent_mm is not None:
        payload["extent_mm"] = np.asarray(ds.extent_mm, dtype=np.float64)
    payload["sensor_type"] = np.array(ds.sensor_type)
    payload["sub_anatomy"] = np.array(ds.sub_anatomy)
    if ds.el_xyz_mm is not None:
        payload["el_xyz_mm"] = np.asarray(ds.el_xyz_mm, dtype=np.float64)
    if ds.label_2cls is not None:
        payload["label_2cls"] = np.asarray(ds.label_2cls, dtype=np.int64)
    if ds.pathology_id is not None:
        payload["pathology_id"] = np.asarray(ds.pathology_id, dtype=np.int64)
    np.savez_compressed(out, **payload)
    return out


def _scalar_str(val: Any) -> str:
    arr = np.asarray(val)
    if arr.ndim == 0:
        return str(arr.item())
    return str(arr.flat[0])


def load_gate0_dataset(path: str | Path) -> Gate0Dataset:
    """Load and validate a Gate 0 dataset from `.npz` or MATLAB v7 `.mat`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Gate 0 dataset not found: {p}")

    if p.suffix.lower() == ".npz":
        raw = np.load(p, allow_pickle=False)
        data = {k: raw[k] for k in raw.files}
    elif p.suffix.lower() == ".mat":
        raw = sio.loadmat(p, squeeze_me=True)
        data = {k: v for k, v in raw.items() if not k.startswith("__")}
    else:
        raise ValueError(f"Unsupported Gate 0 extension {p.suffix!r} (expected .npz or .mat)")

    missing = [k for k in REQUIRED_FIELDS if k not in data]
    if missing:
        raise ValueError(f"Gate 0 dataset {p.name} is missing required fields: {missing}")

    v_ref10 = np.asarray(data["V_ref_10k"], dtype=np.complex128)
    v_ref100 = np.asarray(data["V_ref_100k"], dtype=np.complex128)
    if v_ref10.ndim == 1:
        v_ref10 = v_ref10[None, :]
    if v_ref100.ndim == 1:
        v_ref100 = v_ref100[None, :]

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
        mode=_scalar_str(data["mode"]),
        protocol=_scalar_str(data["protocol"]),
        anatomy_image=(
            np.asarray(data["anatomy_image"], dtype=np.float32)
            if "anatomy_image" in data
            else None
        ),
        extent_mm=(
            np.asarray(data["extent_mm"], dtype=np.float64)
            if "extent_mm" in data
            else None
        ),
        provenance=_scalar_str(data["provenance"]) if "provenance" in data else "UNKNOWN",
        sensor_type=_scalar_str(data["sensor_type"]) if "sensor_type" in data else "ring_g2a",
        sub_anatomy=_scalar_str(data["sub_anatomy"]) if "sub_anatomy" in data else "",
        el_xyz_mm=(
            np.asarray(data["el_xyz_mm"], dtype=np.float64)
            if "el_xyz_mm" in data
            else None
        ),
        label_2cls=(
            np.asarray(data["label_2cls"], dtype=np.int64).reshape(-1)
            if "label_2cls" in data
            else None
        ),
        pathology_id=(
            np.asarray(data["pathology_id"], dtype=np.int64).reshape(-1)
            if "pathology_id" in data
            else None
        ),
    )
    validate_gate0_dataset(ds)
    return ds


def split_disjoint_subjects(
    subject_id: np.ndarray,
    *,
    train_subjects: Sequence[int],
    val_subjects: Sequence[int],
    test_subjects: Sequence[int],
) -> Dict[str, np.ndarray]:
    """Return strictly disjoint boolean masks across subjects (Anti-Slip Rule #2)."""
    tr_s = set(int(x) for x in train_subjects)
    va_s = set(int(x) for x in val_subjects)
    te_s = set(int(x) for x in test_subjects)
    if (tr_s & va_s) or (tr_s & te_s) or (va_s & te_s):
        raise ValueError(
            f"Subject leakage detected across splits: train={tr_s}, val={va_s}, test={te_s}"
        )
    sids = np.asarray(subject_id, dtype=np.int64).reshape(-1)
    return {
        "train": np.isin(sids, list(tr_s)),
        "val": np.isin(sids, list(va_s)),
        "test": np.isin(sids, list(te_s)),
    }
