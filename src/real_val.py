"""Streaming loader & CV helpers for real 16-electrode phantom data (`eehernandez` 1022.1).

Handles verified dataset quirks:
  - `labels.csv` trailing non-numeric footer row `'Unknown Circles:,0'`
  - `voltage.csv` corrupted Block 0 (`# Counter:2`) dropped; retains 722 clean blocks (`# Counter:3..724`)
  - Conditional `fs = 128.0 Hz` metadata claim for the 9.75-10.25 Hz DFT band (carrier freq UNVERIFIED)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

DEFAULT_FS_META_HZ = 128.0
RAIL_SAT_VALUE = 4095.0
N_ELEC = 16
BLOCK_SAMPLES = 2048


def parse_labels_csv(labels_path: str | Path) -> Tuple[np.ndarray, int]:
    """Parse `labels.csv`, skipping non-numeric footer rows such as `'Unknown Circles:,0'`."""
    raw = pd.read_csv(labels_path, header=None, dtype=str)
    xy_list: List[Tuple[float, float]] = []
    skipped = 0
    for i in range(len(raw)):
        try:
            xy_list.append((float(raw.iloc[i, 0]), float(raw.iloc[i, 1])))
        except (ValueError, TypeError):
            skipped += 1
    return np.asarray(xy_list, dtype=np.float64), skipped


def extract_block_features(
    block_arr: np.ndarray,
    band_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-electrode AC RMS, band-limited DFT magnitude, and rail-saturation fraction."""
    if block_arr.shape[0] != N_ELEC:
        raise ValueError(f"Expected {N_ELEC} electrode rows, got {block_arr.shape}")
    ac = block_arr - block_arr.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(ac**2, axis=1))
    spec = np.abs(np.fft.rfft(ac, axis=1))
    dft = np.sqrt(np.mean(spec[:, band_mask] ** 2, axis=1))
    sat = np.mean(block_arr == RAIL_SAT_VALUE, axis=1)
    return rms, dft, sat


def load_eehernandez_1022_1(
    dataset_dir: str | Path,
    fs_meta_hz: float = DEFAULT_FS_META_HZ,
    dft_band_hz: Tuple[float, float] = (9.75, 10.25),
    drop_block0: bool = True,
) -> Dict[str, np.ndarray | float | int]:
    """Stream `labels.csv` + `voltage.csv`, drop corrupted Block 0, and return normalized features."""
    ds_dir = Path(dataset_dir)
    xy_raw, skipped_footer = parse_labels_csv(ds_dir / "labels.csv")

    freqs = np.fft.rfftfreq(BLOCK_SAMPLES, d=1.0 / fs_meta_hz)
    band_mask = (freqs >= dft_band_hz[0]) & (freqs <= dft_band_hz[1])

    rms_list: List[np.ndarray] = []
    dft_list: List[np.ndarray] = []
    sat_list: List[np.ndarray] = []
    block_idx = -1
    cur_rows: List[np.ndarray] = []

    def _flush(bi: int, rows: List[np.ndarray]) -> None:
        if drop_block0 and bi == 0:
            return
        arr = np.asarray(rows, dtype=np.float64)
        rms_b, dft_b, sat_b = extract_block_features(arr, band_mask)
        rms_list.append(rms_b)
        dft_list.append(dft_b)
        sat_list.append(sat_b)

    with open(ds_dir / "voltage.csv", "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                if cur_rows:
                    _flush(block_idx, cur_rows)
                    cur_rows = []
                block_idx += 1
            else:
                cur_rows.append(np.fromstring(s, sep=",", dtype=np.float64))
        if cur_rows:
            _flush(block_idx, cur_rows)

    rms = np.asarray(rms_list, dtype=np.float64)
    dft = np.asarray(dft_list, dtype=np.float64)
    sat = np.asarray(sat_list, dtype=np.float64)
    xy = xy_raw[1:] if drop_block0 else xy_raw
    if len(rms) != len(xy):
        raise ValueError(f"Voltage blocks ({len(rms)}) do not match labels ({len(xy)})")

    rms_n = rms / np.maximum(np.linalg.norm(rms, axis=1, keepdims=True), 1e-15)
    dft_n = dft / np.maximum(np.linalg.norm(dft, axis=1, keepdims=True), 1e-15)
    return {
        "xy": xy,
        "rms_norm": rms_n,
        "dft_norm": dft_n,
        "comb_norm": np.hstack([rms_n, dft_n]),
        "sat_frac": sat,
        "skipped_footer_rows": skipped_footer,
        "dropped_block0": int(drop_block0),
        "fs_meta_hz_conditional": fs_meta_hz,
    }


def fit_circle_ls(xy: np.ndarray) -> Tuple[float, float, float, float]:
    """Least-squares circle fit returning `(cx, cy, radius_mean, radius_std)`."""
    x, y = xy[:, 0], xy[:, 1]
    x0, y0 = float(x.mean()), float(y.mean())
    r0 = float(np.hypot(x - x0, y - y0).mean())
    sol = least_squares(lambda p: np.hypot(x - p[0], y - p[1]) - p[2], x0=[x0, y0, r0])
    cx, cy, r = sol.x
    radii = np.hypot(x - cx, y - cy)
    return float(cx), float(cy), float(r), float(radii.std())


def make_strided_block_splits(
    n_samples: int,
    n_splits: int = 5,
    block_width: int = 20,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Non-leaky periodic strided block CV ensuring full angular coverage per fold."""
    block_id = np.arange(n_samples) // block_width
    folds = block_id % n_splits
    return [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(n_splits)]


def make_contiguous_seq_splits(
    n_samples: int,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Strict sequential contiguous block CV splits."""
    folds = np.zeros(n_samples, dtype=int)
    for k in range(n_splits):
        s0 = k * n_samples // n_splits
        s1 = (k + 1) * n_samples // n_splits
        folds[s0:s1] = k
    return [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(n_splits)]
